# 🍽️ Restaurant Menu Recommender

**Generative AI Mini-Project AI-08 · T.I.M.E. Placement Training**
Tech stack: Streamlit · Groq API · Pandas · MongoDB (PyMongo)

A customer types one sentence ("vegetarian, not too spicy, under ₹300, no nuts") and the app recommends
**3 dishes and a main + side combo, only from the uploaded menu**. Allergens, diet and budget are filtered with
pandas *before* the AI is called, and every dish the AI returns is verified against the menu.

**Live app:** https://restaurant-menu-recommender-3pff8ohappfny3c486ps37t.streamlit.app/

---

## 1. Problem and dataset source

Choosing from a long menu is slow, and a wrong choice can be dangerous for people with allergies.
This app turns a free-text request into structured preferences, filters the menu safely, and lets an LLM
explain *why* each remaining dish suits the customer.

| Item | Detail |
|---|---|
| File | `data/restaurant_menu.csv` (64 dishes, 5 cuisines) |
| Source | **Synthetic** menu written for this project (no real restaurant or personal data) |
| Required columns | `item_id, dish_name, cuisine, veg, spice_level, price, allergens` |
| Optional column | `category` (`main/side/starter/dessert/beverage`) - if missing it is inferred from the dish name, used for the main + side combo |
| Allergen format | `nuts;dairy` or `none`. A **blank** value is treated as *unknown* and hidden whenever an allergy is declared |

## 2. Architecture and AI workflow

```mermaid
flowchart TD
    A[Upload CSV / sample / saved menu] --> B[Validate with pandas]
    B -->|invalid| X[Clear error in UI]
    B --> M[(MongoDB: menus, menu_items)]
    B --> C[Customer sentence]
    C --> D[Groq LLM: extract preferences as JSON]
    D --> E[Sanitise JSON + regex safety net for allergens, diet, budget]
    E --> F[User can correct preferences in the UI]
    F --> G[pandas HARD filters: diet, allergens, budget]
    G -->|nothing left| N[Explain why: cheapest valid dish]
    G --> H[pandas SOFT filters: spice, cuisine; capped slice]
    H --> I[Groq LLM: 3 dishes + combo as item_ids]
    I --> J[Validate every item_id + budget with pandas]
    J -->|invented / filtered-out id| R[Rejected, replaced from filtered menu]
    J --> K[Cards: name, price, reason]
    K --> L[(MongoDB: recommendations, feedback)]
```

### How the CRITICAL rule is enforced (defence in depth)

1. Allergens, diet and budget are filtered **with pandas before** the AI sees anything.
2. The AI only receives a **capped slice** of safe dishes (max 6 per category, 7 columns). It never sees the whole CSV and never sees blocked dishes.
3. Every `item_id` the AI returns must be one of those candidates. Unknown ids are logged as **invented**, ids that exist but were filtered out are logged as **filtered-out**; both are rejected.
4. A final independent pandas re-check runs on the dishes that will actually be displayed.
5. Prices, combo totals, counts and averages are always computed by pandas, never by the LLM.
6. If the AI fails or returns garbage, the user gets a clear message and filtered (not invented) dishes.

### Prompts (all in `prompts/`)

| File | Purpose |
|---|---|
| `preference_extraction_v1.txt` | Baseline: extract `diet, max_budget, spice, cuisines, allergens` as JSON |
| `preference_extraction_v2.txt` | **The one prompt change:** v1 + 4 worked examples (few-shot) |
| `recommendation_v1.txt` | Pick N dishes + one main/side combo using only `CANDIDATE_DISHES` ids |

### Model

Default: **`openai/gpt-oss-120b`** on the Groq API (`GROQ_MODEL`).
Groq retired `llama-3.3-70b-versatile` on 16 Aug 2026 and recommends this model as the replacement.
Check <https://console.groq.com/docs/models> if Groq changes its lineup and set `GROQ_MODEL` accordingly.

## 3. Project structure

```
├── app.py                      Streamlit UI (menu upload, preferences form, cards, history)
├── requirements.txt
├── requirements-dev.txt        pytest + mongomock
├── .env.example                variable names only, no secrets
├── data/restaurant_menu.csv    sample menu (64 rows)
├── prompts/                    every prompt used by the app
├── src/
│   ├── config.py               secrets from st.secrets or .env
│   ├── data_loader.py          CSV reading + validation
│   ├── allergens.py            allergen vocabulary + text safety-net
│   ├── preferences.py          Preferences schema, JSON sanitising
│   ├── filters.py              pandas hard/soft filters
│   ├── llm.py                  Groq wrapper + error handling
│   ├── recommender.py          the full pipeline + validation
│   └── db.py                   MongoDB (menus, items, history, feedback, test runs)
├── tests/                      pytest suite + live test runner
├── scripts/seed_mongodb.py     load the sample menu into MongoDB
├── test-log.md                 generated from real runs
└── docs/VIVA_GUIDE.md          explanation + likely viva questions
```

## 4. MongoDB design

| Collection | What is stored |
|---|---|
| `menus` | name, SHA-256 content hash (prevents duplicates), row count, upload time |
| `menu_items` | one document per dish, linked by `menu_id`; unique index on `(menu_id, item_id)` |
| `recommendations` | request text, final preferences, status, recommended ids, combo, filter trace, **invented / filtered-out ids**, model, prompt version |
| `feedback` | 👍/👎 linked to a recommendation |
| `test_runs` | results of `tests/run_test_inputs.py --mongo` |

MongoDB is optional at runtime: if the connection fails the app shows a warning in the sidebar and keeps working without history.
No personal data is stored (only an anonymous random session id).

## 5. Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                   # then fill in GROQ_API_KEY and MONGODB_URI
python scripts/seed_mongodb.py                         # optional: store the sample menu in MongoDB
streamlit run app.py
```

## 6. Deploy on Streamlit Community Cloud

1. Push the repo to GitHub (`.env` and `secrets.toml` are git-ignored).
2. On <https://share.streamlit.io> choose the repo, branch `main`, main file `app.py`.
3. **Advanced settings → Secrets**: paste the contents of `.streamlit/secrets.toml.example` with your real values.
4. In MongoDB Atlas → *Network Access*, allow `0.0.0.0/0` (Streamlit Cloud has no fixed IP).
5. Deploy, open the link, press **Use the sample menu** and confirm it works end-to-end.

## 7. Testing

### Offline tests (no API key needed) - 36 tests, all passing
```bash
python -m pytest -q
```
They cover CSV validation, allergen filtering (including "no nuts" never returning a nut dish), unknown allergen
data, impossible budgets, invented-dish rejection, an LLM that returns a nut dish on purpose, combo budget
checks, API errors, garbage AI output, MongoDB round-trips (mongomock) and a headless run of the real Streamlit UI.

### Live tests with the real model (12 customer inputs)
```bash
python tests/run_test_inputs.py --version v1     # baseline prompt
python tests/run_test_inputs.py --version v2     # after the one prompt change
```
Results (pass / fail per input, with reasons) are written to **[`test-log.md`](test-log.md)** automatically.
They include the required edge cases: an impossible budget (T05) and nut allergies (T03, T04, T11).

> **Status:** final results from `test-log.md`:
>
> | Prompt | Extraction correct | Recommendation safety | Overall |
> |---|---|---|---|
> | v1 | 12/12 | 12/12 | 12/12 |
> | v2 | 12/12 | 12/12 | 12/12 |

## 8. Improvement and re-test

**One change:** added four worked examples to the extraction prompt (`v1 → v2`). Nothing else was changed.
The comparison table and an honest verdict (helped / no change / worse) are generated into `test-log.md`
from the two real runs. LLM output is not fully deterministic and 12 cases is small, so differences of one
case may be noise.

## 9. Responsible AI checks

- **Allergen data comes from the menu file only.** The AI never decides what is in a dish; a note is shown in the UI on every result.
- A *"no nuts"* request can never return a nut dish: tested offline (including an LLM that tries to return one) and live (T03, T04, T11).
- Allergy statements in the sentence are also caught by a regex safety net, so a missed LLM extraction cannot drop an allergen.
- Dishes with unknown (blank) allergen data are hidden when an allergy is declared.
- The *vegan* diet is an approximation (veg dishes that list no dairy/egg); the app says so.
- No real personal or confidential data is used; the sample menu is synthetic and users are told not to type personal details.
- The API key lives only in `.env` / Streamlit Secrets, never in code.

## Latest test results

v1: 12/12 passed. v2: 12/12 passed. The one prompt change (adding 4 worked examples) did not change the result on these 12 cases.

## Live app link

https://restaurant-menu-recommender-3pff8ohappfny3c486ps37t.streamlit.app/
