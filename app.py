"""Restaurant Menu Recommender - Streamlit UI.

Flow:  load menu (CSV) -> describe what you want -> AI extracts preferences ->
       you correct them -> pandas filters -> AI picks 3 dishes + a combo ->
       every dish is validated against the menu -> cards + MongoDB log.
"""
from __future__ import annotations

import uuid

import pandas as pd
import streamlit as st

from src.allergens import ALLERGEN_CHOICES, detect_allergens_in_text, normalise_user_allergens
from src.config import SAMPLE_MENU_PATH, get_settings
from src.data_loader import MenuValidationError, read_menu_csv
from src.db import MongoStore
from src.llm import GroqLLM, LLMError
from src.preferences import (
    DIET_VALUES,
    MAX_BUDGET_CAP,
    SPICE_VALUES,
    Preferences,
    match_cuisines,
)
from src.recommender import DishCard, RecommendationResult, extract_preferences, recommend

st.set_page_config(page_title="Restaurant Menu Recommender", page_icon="🍽️", layout="wide")

ALLERGEN_NOTE = (
    "⚠️ **Allergen information comes from the menu file only.** The AI does not know what is "
    "really in a dish. Always confirm allergies with the restaurant staff."
)
EXAMPLES = [
    "Veg only, not too spicy, under 300 rupees",
    "I have a nut allergy, something non-veg under 400",
    "South Indian breakfast for ₹150, no dairy",
    "Spicy Chinese starter and a main, budget 500",
]


# ------------------------------------------------------------------ resources
@st.cache_resource(show_spinner=False)
def get_store(uri: str | None, db_name: str) -> MongoStore:
    return MongoStore(uri, db_name)


@st.cache_resource(show_spinner=False)
def get_llm(api_key: str, model: str) -> GroqLLM:
    return GroqLLM(api_key, model)


def init_state() -> None:
    defaults = {
        "menu": None, "menu_name": None, "menu_id": None, "menu_error": None,
        "last_upload_sig": None, "prefs": Preferences(), "prefs_ver": 0, "prefs_text": None,
        "raw_prefs": None, "result": None, "record_id": None, "feedback_given": False,
        "session_id": uuid.uuid4().hex[:12],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def set_menu(df: pd.DataFrame, name: str, store: MongoStore, menu_id: str | None = None) -> None:
    st.session_state.menu = df
    st.session_state.menu_name = name
    st.session_state.menu_error = None
    st.session_state.menu_id = menu_id or store.save_menu(df, name)
    st.session_state.result = None
    st.session_state.record_id = None
    st.session_state.prefs = Preferences()
    st.session_state.prefs_ver += 1


# ------------------------------------------------------------------- sidebar
def sidebar(settings, store: MongoStore) -> None:
    with st.sidebar:
        st.header("⚙️ System status")
        if settings.has_groq_key:
            st.success(f"Groq API key found\n\nModel: `{settings.groq_model}`")
        else:
            st.error("GROQ_API_KEY missing. Add it to `.env` or Streamlit Secrets.")
        if store.available:
            st.success(f"MongoDB connected\n\nDatabase: `{settings.mongodb_db}`")
        else:
            st.warning(f"MongoDB not connected - history is disabled.\n\n{store.last_error or ''}")
            if st.button("Retry MongoDB connection"):
                get_store.clear()
                st.rerun()
        st.caption(f"Extraction prompt: `{settings.prompt_version}` · session `{st.session_state.session_id}`")
        st.divider()
        st.caption("Do not type personal or confidential information. Requests are stored (without any "
                   "personal details) to improve the app.")


# ------------------------------------------------------------- step 1: menu
def menu_section(store: MongoStore) -> None:
    st.subheader("1 · Load the menu")
    uploaded = st.file_uploader("Upload a menu CSV", type=["csv"],
                                help="Required columns: item_id, dish_name, cuisine, veg, spice_level, price, allergens")
    col_a, col_b = st.columns([1, 2])

    if uploaded is None:
        st.session_state.last_upload_sig = None
    else:
        sig = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.last_upload_sig != sig:
            st.session_state.last_upload_sig = sig
            try:
                set_menu(read_menu_csv(uploaded), uploaded.name, store)
            except MenuValidationError as exc:
                st.session_state.menu = None
                st.session_state.menu_error = exc.problems

    if col_a.button("Use the sample menu"):
        set_menu(read_menu_csv(str(SAMPLE_MENU_PATH)), "restaurant_menu.csv (sample)", store)

    saved = store.list_menus() if store.available else []
    if saved:
        with col_b:
            labels = {f"{m['name']} · {m['rows']} dishes": m["id"] for m in saved}
            choice = st.selectbox("…or load a menu saved in MongoDB", list(labels), index=None, placeholder="Choose a saved menu")
            if choice and st.button("Load saved menu"):
                df = store.load_menu(labels[choice])
                if df is None:
                    st.session_state.menu_error = ["Could not load that menu from MongoDB."]
                else:
                    set_menu(df, choice, store, menu_id=labels[choice])

    if st.session_state.menu_error:
        st.error("**This menu file cannot be used:**\n\n" + "\n".join(f"- {p}" for p in st.session_state.menu_error))

    menu = st.session_state.menu
    if menu is None:
        st.info("Upload a CSV or click **Use the sample menu** to start.")
        return

    st.success(f"Menu loaded: **{st.session_state.menu_name}**")
    cols = st.columns(5)
    cols[0].metric("Dishes", len(menu))
    cols[1].metric("Veg dishes", int((menu["veg"] == "Yes").sum()))
    cols[2].metric("Cuisines", int(menu["cuisine"].nunique()))
    cols[3].metric("Average price", f"₹{menu['price'].mean():.0f}")
    cols[4].metric("Price range", f"₹{menu['price'].min():g} - ₹{menu['price'].max():g}")
    with st.expander("Preview the menu", expanded=False):
        st.dataframe(menu, hide_index=True)
    unknown = int((menu["allergens"] == "unknown").sum())
    if unknown:
        st.warning(f"{unknown} dish(es) have no allergen information. They are excluded whenever you declare an allergy.")


# ------------------------------------------------- step 2/3: request + prefs
def request_section(settings, store: MongoStore) -> None:
    menu: pd.DataFrame = st.session_state.menu
    st.subheader("2 · Tell us what you feel like eating")
    st.caption("Try: " + " · ".join(f"“{e}”" for e in EXAMPLES[:2]))
    text = st.text_area("Describe your taste, diet, budget and allergies in one sentence", key="user_text",
                        height=90, placeholder=EXAMPLES[0])

    if st.button("🔍 Understand my request", type="primary"):
        if not text.strip():
            st.warning("Please type what you want first.")
        elif not settings.has_groq_key:
            st.error("GROQ_API_KEY is missing, so the AI cannot read your request. You can still set preferences manually below.")
        else:
            try:
                with st.spinner("Reading your request…"):
                    prefs, raw = extract_preferences(text, menu, get_llm(settings.groq_api_key, settings.groq_model),
                                                     settings.prompt_version)
                st.session_state.prefs, st.session_state.raw_prefs = prefs, raw
                st.session_state.prefs_text = text
                st.session_state.prefs_ver += 1
                st.session_state.result = None
            except LLMError as exc:
                st.error(f"{exc}\n\nYou can still set your preferences manually below.")

    # ---- editable preferences
    prefs: Preferences = st.session_state.prefs
    ver = st.session_state.prefs_ver
    st.subheader("3 · Check your preferences")
    st.caption("These were extracted by the AI from your sentence. Correct anything that is wrong, then press **Find dishes**.")
    cuisine_options = sorted(menu["cuisine"].unique())
    allergen_options = sorted(set(ALLERGEN_CHOICES) | set(prefs.allergens))

    with st.form("prefs_form"):
        c1, c2, c3 = st.columns(3)
        diet = c1.selectbox("Diet", DIET_VALUES, index=DIET_VALUES.index(prefs.diet), key=f"diet_{ver}")
        budget = c2.number_input("Max budget (₹, 0 = no limit)", min_value=0, max_value=MAX_BUDGET_CAP,
                                 value=int(prefs.max_budget or 0), step=10, key=f"budget_{ver}")
        spice = c3.selectbox("Spice level", SPICE_VALUES, index=SPICE_VALUES.index(prefs.spice), key=f"spice_{ver}")
        c4, c5 = st.columns(2)
        cuisines = c4.multiselect("Cuisines", cuisine_options,
                                  default=match_cuisines(prefs.cuisines, cuisine_options), key=f"cuis_{ver}")
        allergens = c5.multiselect("Allergies - dishes with these are never shown", allergen_options,
                                   default=prefs.allergens, key=f"allg_{ver}")
        submitted = st.form_submit_button("🍽️ Find dishes", type="primary")

    if st.session_state.raw_prefs is not None:
        with st.expander("What the AI extracted (raw JSON)"):
            st.json(st.session_state.raw_prefs)

    if submitted:
        final_allergens = normalise_user_allergens(allergens)
        if st.session_state.prefs_text != text:
            # the sentence was never analysed -> still catch "no nuts" style statements
            auto = detect_allergens_in_text(text)
            if auto - final_allergens:
                st.info(f"Added allergens found in your sentence: {', '.join(sorted(auto - final_allergens))}")
            final_allergens |= auto
        final = Preferences(diet=diet, max_budget=float(budget) if budget > 0 else None, spice=spice,
                            cuisines=cuisines, allergens=sorted(final_allergens))
        st.session_state.prefs = final
        run_recommendation(settings, store, final, text)


def run_recommendation(settings, store: MongoStore, prefs: Preferences, text: str) -> None:
    menu = st.session_state.menu
    if not settings.has_groq_key:
        # Filters still run so the user gets *something*, but the AI part needs the key.
        st.error("GROQ_API_KEY is missing - cannot call the AI. Showing nothing rather than unverified dishes.")
        return
    try:
        llm = get_llm(settings.groq_api_key, settings.groq_model)
        with st.spinner("Filtering the menu and asking the AI…"):
            result = recommend(menu, prefs, text, llm)
    except LLMError as exc:
        st.error(str(exc))
        return
    st.session_state.result = result
    st.session_state.feedback_given = False
    doc = {
        "session_id": st.session_state.session_id,
        "menu_id": st.session_state.menu_id,
        "menu_name": st.session_state.menu_name,
        "user_text": text,
        "preferences": prefs.to_dict(),
        "model": settings.groq_model,
        "prompt_version": settings.prompt_version,
        **result.to_log_dict(),
    }
    st.session_state.record_id = store.log_recommendation(doc)


# ----------------------------------------------------------- step 4: results
def dish_card(dish: DishCard, label: str = "") -> None:
    with st.container(border=True):
        left, right = st.columns([4, 1])
        with left:
            st.markdown(f"#### {label}{dish.dish_name}")
            veg = "🟢 Veg" if dish.veg == "Yes" else "🔴 Non-veg"
            st.caption(f"{dish.cuisine} · {dish.category} · {veg} · {'🌶️' * dish.spice_level} ({dish.spice_level}/5)")
            st.write(dish.reason)
            allergens = "none listed" if dish.allergens == "none" else dish.allergens.replace(";", ", ")
            note = "  ·  _picked by the app's filters_" if dish.source == "filter" else ""
            st.caption(f"Allergens (menu file): {allergens}  ·  ID: {dish.item_id}{note}")
        right.metric("Price", f"₹{dish.price:g}")


def results_section(prefs: Preferences) -> None:
    result: RecommendationResult | None = st.session_state.result
    if result is None:
        return
    st.subheader("4 · Your recommendations")

    for notice in result.notices:
        st.info(notice)

    if result.status == "no_match":
        st.warning(result.message)
    elif result.status == "llm_error":
        st.error(f"The AI could not answer: {result.message}")
        if result.matched is not None:
            st.write("Here are the dishes that match your filters, chosen without the AI:")
            st.dataframe(result.matched[["item_id", "dish_name", "cuisine", "veg", "spice_level", "price", "allergens"]],
                         hide_index=True)
    else:
        for i, dish in enumerate(result.dishes, 1):
            dish_card(dish, label=f"{i}. ")
        if result.combo:
            c = result.combo
            with st.container(border=True):
                st.markdown("#### 🍱 Suggested combo: main + side")
                st.write(f"**{c.main.dish_name}** (₹{c.main.price:g})  +  **{c.side.dish_name}** (₹{c.side.price:g})")
                st.write(c.reason)
                budget_txt = f"Within your ₹{prefs.max_budget:g} budget" if prefs.max_budget is not None else "No budget set"
                st.metric("Combo total", f"₹{c.total_price:g}", help=budget_txt)
                st.caption(f"{budget_txt} · total calculated by the app (pandas), not by the AI")

    with st.expander("How the menu was filtered (calculated with pandas)"):
        st.dataframe(pd.DataFrame(result.trace, columns=["Step", "Dishes left"]), hide_index=True)
        st.caption(f"{len(result.candidate_ids)} dishes (max 6 per category) were sent to the AI - never the whole CSV. "
                   f"Invented dishes blocked: {len(result.invented_ids)} · Filtered-out dishes blocked: {len(result.filtered_out_ids)}")

    st.caption(ALLERGEN_NOTE)

    if result.status == "ok" and st.session_state.record_id:
        if st.session_state.feedback_given:
            st.success("Thanks for your feedback!")
        else:
            st.write("Was this helpful?")
            f1, f2, _ = st.columns([1, 1, 6])
            store: MongoStore = get_store(get_settings().mongodb_uri, get_settings().mongodb_db)
            if f1.button("👍 Yes"):
                store.save_feedback(st.session_state.record_id, True)
                st.session_state.feedback_given = True
                st.rerun()
            if f2.button("👎 No"):
                store.save_feedback(st.session_state.record_id, False)
                st.session_state.feedback_given = True
                st.rerun()


# ------------------------------------------------------------------ history
def history_tab(store: MongoStore) -> None:
    st.subheader("Request history")
    if not store.available:
        st.info("Connect MongoDB (set `MONGODB_URI`) to store and view history.")
        return
    hist = store.history(200)
    if hist.empty:
        st.info("No requests logged yet. Make a recommendation first.")
        return
    c = st.columns(4)
    c[0].metric("Requests", len(hist))
    c[1].metric("Successful", int((hist["status"] == "ok").sum()))
    c[2].metric("No match", int((hist["status"] == "no_match").sum()))
    budgets = pd.to_numeric(hist["max_budget"], errors="coerce")
    c[3].metric("Average budget", f"₹{budgets.mean():.0f}" if budgets.notna().any() else "-")
    st.dataframe(hist, hide_index=True)
    fb = store.feedback_frame()
    if not fb.empty and "helpful" in fb:
        st.caption(f"Feedback: {int(fb['helpful'].sum())} helpful / {int((~fb['helpful']).sum())} not helpful")


def about_tab() -> None:
    st.subheader("How it works")
    st.markdown(
        """
1. **Validate** the CSV (columns, types, duplicate ids) with pandas.
2. **Extract preferences** with the Groq LLM as JSON, then cross-check them against your sentence.
3. **Filter with pandas** by diet, allergens and budget *before* the AI is called.
4. **Send only a small slice** (max 6 dishes per category, 7 columns) to the AI.
5. The AI returns **item_ids**. Each id must be one of the filtered candidates, otherwise it is rejected.
6. Prices, totals and counts are **calculated by pandas**, never by the AI.
7. Everything is logged to **MongoDB** (preferences, ids, blocked dishes, feedback).
"""
    )
    st.subheader("Responsible AI")
    st.markdown(ALLERGEN_NOTE)
    st.markdown("- No real personal or confidential data is used or stored.\n"
                "- A request such as *'no nuts'* can never return a dish whose menu row lists nuts.\n"
                "- Dishes with unknown allergen info are hidden when an allergy is declared.\n"
                "- The vegan diet is an approximation: it excludes veg dishes that list dairy or egg.")


# --------------------------------------------------------------------- main
def main() -> None:
    init_state()
    settings = get_settings()
    store = get_store(settings.mongodb_uri, settings.mongodb_db)
    sidebar(settings, store)

    st.title("🍽️ Restaurant Menu Recommender")
    st.caption("Describe what you want in a sentence and get dishes — only from the uploaded menu.")
    st.caption(ALLERGEN_NOTE)

    tab_main, tab_hist, tab_about = st.tabs(["🍽️ Recommend", "🕘 History (MongoDB)", "ℹ️ About & Responsible AI"])
    with tab_main:
        menu_section(store)
        if st.session_state.menu is not None:
            request_section(settings, store)
            results_section(st.session_state.prefs)
    with tab_hist:
        history_tab(store)
    with tab_about:
        about_tab()


main()
