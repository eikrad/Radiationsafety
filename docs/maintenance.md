# Maintenance Log

Weekly dependency and health checks for the Radiationsafety RAG project.

---

## 2026-12-30

**Summary:** nothing broken on `staging`. No new advisories; the three known ones (`orjson`, `pillow`, `chromadb`) still have no fixed release. Routine updates only.

### Checks performed
- Branch `claude/modest-faraday-f78h5u` started from `origin/staging` (`7713429`), whose CI is green.
- Baseline **before changes** (Node 22.24.0, Python 3.12): 753 backend tests, pre-commit, `ruff`, `black`, `isort`, `mypy`, frontend lint, build and 78 unit tests all green.
- `pip-audit`, `npm audit`, `uv lock --upgrade --dry-run`, `npm outdated`, FastAPI and Oxlint release notes. Versions published on the day of the run were left out.
- The Weekly Security Audit on `master` "passed" on Dec 28, but `master` still has the broken audit step. The fix is on `staging` (2026-12-23) and works only after the next release.

### Security findings
`npm audit`: 0. `pip-audit`: the same three packages before and after.

| Package | Status |
|---|---|
| `orjson` 3.13.0 (via chromadb, langsmith, langgraph-sdk) | PYSEC-2026-4403 to -4406, **no fixed release**. Exposure here is low (see 2026-12-16). Owner decision below |
| `pillow` 13.0.0 (via docling) | CVE-2026-137940, no fixed release. Not reachable here (see 2026-12-23) |
| `chromadb` 1.5.9 | Advisories for the HTTP server, no fix. This project uses the embedded client only |

### Updates
- **Python** (`uv.lock` only): `fastapi` 0.168.5 (faster routing, no API change), `openai` 3.76.1, `docling` / `docling-slim` 2.159.2, `mail-parser` 4.19.0, `httpx2` / `httpcore2` 2.18.4, `pypdfium2` 5.16.1, `python-dotenv` 1.2.5, `jsonpointer` 3.13, `langcodes` 3.5.2, `pylatexenc` 2.12, `regex` 2026.12.31, `rpds-py` 2026.12.2; dev: `coverage` 7.18.1.
- **Frontend**: `oxlint` 1.100.0 (exact pin kept). The `libc` fields that npm drops from the lockfile were restored.

### Open Dependabot PRs
- **#244** `vite` 8.4.6: all checks green, no conflict. Safe to merge; not duplicated here.
- **#215** `@testing-library/user-event` 14.6.10: obsolete, `staging` already has 14.6.15. Can be closed.
- **#214** `@playwright/test` 1.65.1: needs the Docker image tag and new screenshots in the same change. 1.66.1 is the latest.

### Not applied
| Package | Now -> available | Why |
|---|---|---|
| **orjson -> meteorjson**: `langchain`, `langchain-core`, `langgraph`, `langgraph-sdk`, `langsmith` | 1.5.3 / 1.9.3 / 1.3.1 / 0.4.15 / 0.14.17 -> 1.7.1 / 1.9.8 / 1.3.6 / 0.4.17 / 0.18.4 | **Owner decision, still recommended.** Adds a temporary fork of `orjson`. It also blocks newer `langchain-openai`, `langchain-google-genai` and `langchain-mistralai` |
| `fastapi` | 0.168.5 -> 0.170.8 | 0.x minors, eleven releases since Dec 27 and four of them today. 0.170 answers `HEAD` on every `GET` route, 0.169.1 changes parameter validation. Wait until it settles |
| `cryptography`, `flatbuffers`, `uuid-utils` | 50 -> 51, 25 -> 26, 0.19 -> 1.3 | Major, transitive |
| `httpx`, `typer`, `zstandard`, `annotated-types` | 0.x minors | May break |
| `numpy`, `torch` + CUDA libraries | 2.5 -> 2.6, 2.15 -> 2.16 | New minors under the ingestion stack; need a real ingestion run |
| `langgraph-prebuilt` | 1.1.3 -> 1.2.0 | Belongs with the `langgraph` update above |
| `anyio`, `pybase64`, `polyfactory`, `huggingface-hub` | minor/patch | Published yesterday or today |

### Verification
After the changes: 753 backend tests, all linters and `mypy`, `uv pip check`, frontend lint, build and 78 unit tests green. Not verified here: live model calls, a docling ingestion run, and the Docker, e2e and visual jobs (CI runs those).

---

## 2026-12-23

**Summary:** the app on `staging` works. One thing was broken: the weekly security audit could never report a vulnerability (fixed). One new advisory (`pillow`, no release with a fix, not reachable here). The `orjson` advisories still have no upstream fix and wait for the owner's decision.

### Checks performed
- Branch `claude/modest-faraday-w6c6u3` started from `origin/staging` (`46960b3`). CI on `staging` is green; the Weekly Security Audit runs of Dec 15 and Dec 21 "passed" (see below for what that was worth).
- Baseline **before changes** (Node 22.24.0, Python 3.12): 753 backend tests, pre-commit, `ruff`, `black`, `isort`, `mypy`, frontend lint, build and 78 unit tests all green.
- `pip-audit` on the environment, `npm audit`, `uv lock --upgrade --dry-run`, `npm outdated`, release notes of the server packages, Docker tags and GitHub Action tags.
- Versions published on the day of the run (Dec 23) were left out.

### Fixed: the weekly audit never reported anything
Both audit steps in `.github/workflows/weekly-audit.yml` ran `REPORT=$(audit ...) || true` and then `STATUS=$?`. That is the status of `|| true`, always 0, so `has_vulns` was always `false` and no issue was ever opened. The same bug was fixed earlier in bandsearch-app. Checked by running the Python step from the old and the new file against the current lockfile: `has_vulns=false` before, `true` after.
**Consequence:** once this is on `master`, the Monday run opens (and then keeps updating) one `security-audit` issue, because the findings below have no upstream fix.

### Security findings
`npm audit`: 0. `pip-audit`: 9 advisories in 3 packages, the same before and after the updates.

| Package | Status |
|---|---|
| `pillow` 13.0.0 (via docling) | **New**, CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9, moderate: `ImageMath` divide or modulo by -1 on a crafted image crashes the process. Fixed in Pillow's repository, not yet released. No installed package except Pillow itself refers to `ImageMath`, so it is not reachable here. |
| `orjson` 3.13.0 (via chromadb, langsmith, langgraph-sdk) | PYSEC-2026-4403 to -4406, still **no fixed release**. Trail of Bits rates them critical in general; exposure here is low (see 2026-12-16). Decision below. |
| `chromadb` 1.5.9 | Four advisories for the HTTP server, no fix. This project uses the embedded client only. |

### Updates
- **Python** (`uv.lock` only): `fastapi` 0.168.4, `starlette` 1.11.2, `python-multipart` 0.0.37, `openai` 3.75.0, `google-genai` 3.12.0, `huggingface-hub` 2.8.0, `jiter` 0.21.0, `pypdf` 7.4.2, `pypdfium2` 5.16.0, `langgraph-checkpoint` 4.4.2, `protobuf` 7.37.1, `opentelemetry-*` 1.46.2 / 0.67b2, `filelock` 4.7.0, `platformdirs` 4.16.0, `pybase64`, `pygments`, `regex`, `soupsieve`, `xlsxwriter`, `cuda-pathfinder`; dev: `ruff` 0.17.8, `virtualenv` 21.19.0, `faker`, `python-discovery`.
  - Behaviour changes checked: `starlette` 1.11.2 no longer backtracks on several parameters in one path segment (`/{a}-{b}`), which this API does not use. `python-multipart` 0.0.35 adds size limits for form *fields*; the upload form has one short field (`folder`).
- **Frontend**: `typescript` 7.0.2 -> 7.1.2 (stricter conditional types; no new errors), `vite` 8.4.5, `@vitejs/plugin-react` 6.4.0, `oxlint` 1.99.0 (exact pin kept), `@testing-library/user-event` 14.6.15 (**replaces Dependabot #215**, which has merge conflicts). The `libc` fields that npm drops from the lockfile were restored.

### Not applied
| Package | Now -> available | Why |
|---|---|---|
| **orjson -> meteorjson**: `langchain-core`, `langgraph`, `langgraph-sdk`, `langsmith`, `langchain` | 1.9.3 / 1.3.1 / 0.4.15 / 0.14.17 / 1.5.3 -> 1.9.6 / 1.3.6 / 0.4.17 / 0.18.2 / 1.7.1 | **Owner decision, recommended.** Adds a temporary fork (fixes promised until 2027-05-31). It now also blocks `langchain-openai` > 1.8.8, `langchain-google-genai` 4.6.1 and `langchain-mistralai` 1.2.1, which need `langchain-core` >= 1.9.4. |
| `cryptography` | 50.0.2 -> 51.0.1 | Major; no advisory for 50.0.2 |
| `flatbuffers`, `uuid-utils` | 25 -> 26, 0.19 -> 1.3 | Major, transitive |
| `httpx`, `typer`, `zstandard` | 0.28 -> 0.29, 0.26 -> 0.27, 0.25 -> 0.26 | 0.x minors, may break |
| `langgraph-prebuilt` | 1.1.3 -> 1.2.0 | `langgraph` 1.3.2 caps it below 1.2.0 |
| `torch` + CUDA libraries | 2.15 -> 2.16 | Large, days old, only used for ingestion; needs a real ingestion run |
| `docling`, `mail-parser`, `httpx2`, `jsonpointer` | patch/minor | Published today |
| `@playwright/test` | 1.64.1 -> 1.66.1 | Needs the Docker image tag and new screenshots in the same change; Dependabot #214 fails `visual` for that reason and has conflicts |
| `astral-sh/setup-uv` | v7 -> 10.4.2 | Three majors. The project publishes no floating `v8`-`v10` tags, so the workflow would have to pin an exact version. v7 still works |
| `uv` in the Dockerfile | 0.12.10 -> 0.14.0 | 0.x minors; needs an image build |

### Correction to the 2026-12-16 entry
It lists `langchain-openai` 1.8.10 and `langchain-mistralai` 1.2.1 as applied. The lockfile has 1.8.8 and 1.2.0; those releases need the meteorjson switch.

### Verification
After the changes: 753 backend tests, all linters and `mypy`, `uv pip check`, imports of the main packages, frontend lint, build and 78 unit tests green. Not verified here: live model calls, a docling ingestion run, and the Docker, e2e and visual jobs (CI runs those).

---

## 2026-12-16

> **Open PRs (`gh api repos/eikrad/Radiationsafety/pulls`):** all target `staging`. None of their packages is touched here. CI per head commit (`check-runs`):
> - **#239** `vite` 8.3.8 -> 8.4.2 (minor; replaces #236) -- all 8 checks green (incl. visual, e2e, docker). Safe to merge. 8.4.4 is already out.
> - **#240** `jsdom` 31.0.1 -> 31.2.0 (minor, dev) -- all 8 checks green. Safe to merge. 31.3.0 is out.
> - **#215** `@testing-library/user-event` 14.6.9 -> 14.6.10 (patch) -- all 8 checks green, safe to merge. 14.6.15 is out.
> - **#225** `@testing-library/jest-dom` 7.0.1 -> 8.0.0 (**major**) -- all 8 checks green, so CI raises no objection. The owner decides.
> - **#214** `@playwright/test` 1.64.1 -> 1.65.1 -- **`visual` still fails** (and with it `test`). Unchanged: it needs the Docker image tag `v1.64.0-noble` raised in `ci.yml` and in the `test:visual:*` scripts, plus new baselines. Not mergeable as is. 1.66.0 is now the latest.
> - **#238** (owner's docs PR, not Dependabot) -- all 8 checks green.

### Checks performed
- `git fetch origin staging`; branch `claude/modest-faraday-ijceon` reset to `origin/staging` (`5235873`, "chore(deps): weekly maintenance 2026-12-09").
- Recent CI: `staging` push run #863 on `5235873` **success**. Dependabot update jobs #123-#126 (Dec 13/14) succeeded. Weekly Security Audit #21 on `master` (Dec 15) **success**. No open `security-audit` issue.
- Baseline **before changes** (mirrors `ci.yml`, Node 22.23.5, Python 3.12.3, uv 0.11.32): `uv sync`; `uv run pytest tests/ -n auto` -> **753 passed**. `pre-commit run --all-files`, `ruff`, `black --check`, `isort --check` and `mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip` are clean. Frontend: `npm ci`, `lint` (Oxlint), `build` (`tsc` 7 + vite) and `test:coverage` -> **78 passed (10 files)**. **Nothing is broken on `staging`.**
- Playwright E2E, visual and docker-integration jobs were **not run** in the sandbox (the proxy blocks browser downloads and there is no Docker). CI runs them.
- Security: `uvx pip-audit --path .venv/lib/python3.12/site-packages`; `npm -C frontend audit`.
- Outdated: `uv lock --upgrade --dry-run`, `uv pip list --outdated`, `npm -C frontend outdated`, Docker Hub tags for the Dockerfile base images.

### Security findings
**`npm -C frontend audit`** -- **0 vulnerabilities**, before and after.

**`pip-audit`** -- **9 findings in 2 packages**, the same before and after. **New this week: `orjson`.**

| Package | Version | Fix | Resolution |
|---|---|---|---|
| `orjson` (transitive: `chromadb`, `langsmith`, `langgraph-sdk`) | 3.13.0 (latest on PyPI) | **none upstream** | **New.** PYSEC-2026-4403/-4404/-4405/-4406 (CVE-2026-111182/-111186/-111189/-120506, published Dec 10): heap buffer overflows in `orjson.dumps()` on attacker-controlled lists/nested arrays, a use-after-free in `loads()` on released memoryviews, and a key-hash collision in `loads()`. orjson has no fixed release. Trail of Bits published a drop-in fork **`meteorjson` 3.13.0** (module `meteorjson`, it does not shadow `orjson`), and the LangChain packages switched to it on Dec 10: `langsmith` >= 0.16.12, `langgraph-sdk` >= 0.4.16, and therefore `langchain-core` >= 1.9.4, `langgraph` >= 1.3.2, `langchain` >= 1.6. **Exposure here is low:** the project never imports orjson; `chromadb` uses it only in its HTTP client/server (this project uses the embedded `PersistentClient`); `langgraph-sdk` is a remote-API client that is not used; `langsmith` serializes with it only when LangSmith tracing is on (`LANGCHAIN_TRACING_V2=false` by default). The migration is **flagged, not applied** (see below). `orjson` stays installed in any case, because `chromadb` 1.5.9 (latest) still requires it. |
| `chromadb` | 1.5.9 (latest on PyPI) | none upstream | Not fixable. PYSEC-2026-311, -3813, -3814, -3815 concern the HTTP server. This project only uses the embedded `PersistentClient`. |

### Dependency updates
**Python** (`uv.lock` only, `pyproject.toml` unchanged, one batched `uv lock --upgrade-package ...`; no package outside the list moved, no packages added or removed; `uv pip check` clean):
- langchain/langgraph set, held **just below the meteorjson switch** (so no new package comes in): `langchain-core` 1.9.2->1.9.3, `langgraph` 1.3.0->1.3.1, `langgraph-sdk` 0.4.14->0.4.15, `langgraph-checkpoint` 4.3.2->4.4.1, `langchain-openai` 1.8.8->1.8.10, `langchain-mistralai` 1.2.0->1.2.1. `langchain` stays 1.5.3, `langsmith` stays 0.14.17.
- LLM clients: `openai` 3.66.0->3.71.0, `google-genai` 3.8.0->3.11.0, `google-auth` 2.63.7.
- Ingestion: `docling`/`docling-slim` 2.157.0->2.159.1, `docling-ibm-models` 4.0.6, `docling-parse` 7.29.1, `transformers` 5.27.1, `huggingface-hub` 2.6.0->2.7.0, `kernels` 0.19.3, `pypdf` 7.3.1->7.4.0, `xlsxwriter` 3.3.6, `mail-parser` 4.15.0, `markdown-it-py` 4.4.0, `soupsieve` 4.1.5.
- Server and other: `fastapi` 0.166.0->0.168.1 (starlette unchanged), `uvicorn` 0.56.0->0.58.0, `grpcio` 1.86.1, `multidict` 7.3.0, `urllib3` 2.8.1, `idna` 3.22, `pyyaml` 6.0.5, `redis` 8.2.1, `filelock` 4.6.1, `jsonpatch`, `pybase64`, `platformdirs`, `regex`, `tqdm`, `python-discovery`, `cuda-pathfinder`.
- Dev: `ruff` 0.17.7, `mypy` 2.4.1->2.5.0 (no new findings), `pytest-xdist` 3.9.0, `virtualenv` 21.18.1, `distlib` 0.4.5.

**Frontend**: `@types/react` 19.3.3->19.3.4 (floor raised to the lockfile); `oxlint` 1.97.0->**1.98.0** (exact pin kept). As in the last two weeks, `npm install` dropped the `libc` fields of the eight `@oxlint/binding-linux-*` lockfile entries; they were restored from the old lockfile (checked: `npm ci` installs only `binding-linux-x64-gnu`). A planted unused variable was still reported (exit 1). Left to Dependabot: `vite` (#239), `jsdom` (#240), `@testing-library/user-event` (#215), `@testing-library/jest-dom` (#225), `@playwright/test` (#214).

**Tooling**:
- `.pre-commit-config.yaml`: hook revisions `black` 26.1.0->26.12.0 and `isort` 7.0.0->9.0.2, the versions the uv environment (and the separate CI steps) already run. Suggested last week; both hooks pass on all files. Separate commit.
- `frontend/Dockerfile` build stage: `node:22.23.4-alpine` -> `node:22.24.0-alpine` (Node 22 LTS security release of Dec 7). CI's `setup-node` (`check-latest: true`) already builds on the newest 22.x. The eMudhra comment still holds (22.23.4 or newer). `nginx:alpine`, `python:3.12-slim`, `busybox:1.37` and all GitHub Action tags are current (the Dependabot `github_actions` job found nothing).

### Major versions and 0.x minors - flagged, NOT applied
| Package | Current | Available | Why held back |
|---|---|---|---|
| **orjson -> meteorjson migration**: `langsmith`, `langgraph-sdk`, `langchain-core`, `langgraph`, `langchain` (+ new `meteorjson`) | 0.14.17 / 0.4.15 / 1.9.3 / 1.3.1 / 1.5.3 | 0.17.0 / 0.4.17 / 1.9.5 / 1.3.4 / 1.7.0 | **Security-motivated, recommended.** It adds a new, one-week-old package (a temporary fork with a maintenance window until 2027-05-31) and raises `langsmith` three 0.x minors, so the owner decides. **Tried locally:** `uv lock --upgrade-package langchain --upgrade-package langchain-core --upgrade-package langgraph --upgrade-package langgraph-sdk --upgrade-package langsmith` -> `uv pip check` clean, **753 tests pass**, `api.main`/`graph.graph` import, meteorjson serializes correctly. `zstandard`/`uuid-utils` do not move. Future langchain-core/langgraph updates are blocked until this is taken |
| `cryptography` (transitive, via `google-auth`) | 50.0.2 | 51.0.1 | Major. pip-audit flags nothing in 50.0.2; google-auth 2.63.7 does not require 51 |
| `httpx` (via chromadb, langchain-core, mistralai, ollama, docling; dev dependency) | 0.28.1 | 0.29.0 | 0.x minor (may break). Used by everything except openai/google-genai. Needs a deliberate check |
| `typer` (via chromadb, docling-core) | 0.26.8 | 0.29.3 (0.27.3 resolvable) | 0.x minor, CLI-only for those packages |
| `flatbuffers` (via onnxruntime) | 25.12.19 | 26.12.11 | Calendar-versioned major, released Dec 11. Not needed |
| `semchunk`, `tenacity`, `tree-sitter`, `tokenizers` 1.0, `doclang` 0.12, `mpmath`, CUDA/`nvidia-*` libraries | various | various | Not resolvable: upstream packages (docling, transformers, torch, langchain) still cap them |
| `@testing-library/jest-dom` | 7.0.1 | 8.0.0 | Dependabot #225, CI green. The owner decides |
| `@playwright/test` | 1.64.1 (pinned) | 1.66.0 | Not a major, but needs the Docker image tag and baselines raised together (#214) |

### Owner attention
- **orjson advisories (new, no upstream fix):** decide on the meteorjson migration above. Low practical risk while LangSmith tracing stays off; higher if tracing is on in a public deployment.
- **#239, #240 and #215 are green and look safe to merge.** #225 (jest-dom 8, major) is also green.
- **#214** still needs the manual fix described above (better to target 1.66.0 directly).

### Post-change verification
`uv sync`; `pytest -n auto` **753 passed**. `pre-commit run --all-files` (with the new hook revisions), `ruff`, `black --check`, `isort --check` and `mypy` are clean; `uv pip check` reports all packages compatible. Imports of `langchain`, `langchain_core` 1.9.3, `langgraph` 1.3.1, `langchain_openai`, `langchain_google_genai`, `langchain_mistralai`, `langchain_ollama`, `langchain_chroma`, `langchain_text_splitters`, `fastapi` 0.168.1, `uvicorn` 0.58.0, `transformers` 5.27.1, `docling` (incl. `DocumentConverter`), `chromadb`, `openai` 3.71.0, `google.genai` 3.11.0, `httpx2`, `pypdf` 7.4.0, `api.main` and `graph.graph` work. Frontend: `npm ci`, `lint`, `build` and `test:coverage` (**78 passed, 10 files**) are clean, `npm ls` is clean and `npm audit` reports **0 vulnerabilities**. `pip-audit` is unchanged from the baseline (4 in `chromadb`, 4 in `orjson`).
**Not verified here:** live LLM/embedding calls with real keys; a docling re-ingestion with 2.159 (the search index is unaffected until re-ingestion); the Docker image build with `node:22.24.0-alpine` and CI's e2e/visual jobs (CI runs them).
Changed files: `uv.lock`, `frontend/package.json`, `frontend/package-lock.json`, `frontend/Dockerfile`, `.pre-commit-config.yaml`, `docs/maintenance.md`. No environment variables added, so `.env.example` is unchanged.

---

## 2026-12-09

> **Open PRs (`gh api repos/eikrad/Radiationsafety/pulls`):** all Dependabot and all targeting `staging`. None of their packages is touched here. CI per head commit (`check-runs`):
> - **#236** `vite` 8.3.8 -> 8.4.1 (minor; replaces #234) -- all 8 checks green (incl. visual, e2e, docker). Safe to merge. 8.4.2 is already out, so Dependabot will follow up.
> - **#215** `@testing-library/user-event` 14.6.9 -> 14.6.10 (patch) -- all 8 checks green, safe to merge. 14.6.14 is out.
> - **#225** `@testing-library/jest-dom` 7.0.1 -> 8.0.0 (**major**) -- all 8 checks green, so CI raises no objection. The owner decides.
> - **#214** `@playwright/test` 1.64.1 -> 1.65.1 -- **`visual` still fails** (and with it `test`). Unchanged from last week: it needs the Docker image tag `v1.64.0-noble` raised in `ci.yml` and in the `test:visual:*` scripts, plus new baselines. Not mergeable as is. 1.65.2 is the latest.

### Checks performed
- `git fetch origin staging`; branch `claude/modest-faraday-bobdfl` created from `origin/staging` (`7eebfca`, "chore(deps): weekly maintenance 2026-12-02").
- Recent CI: `staging` push run #858 on `7eebfca` **success**. Dependabot update jobs #120-#122 (Dec 7) succeeded. Weekly Security Audit #20 on `master` (Dec 7) **success**. No open `security-audit` issue. GitHub Dependabot alerts are disabled for the repository (API answers 403), so they could not be read.
- Baseline **before changes** (mirrors `ci.yml`, Node 22.23.5, Python 3.12.3, uv 0.11.32): `uv sync`; `uv run pytest tests/ -n auto` -> **753 passed**. `pre-commit run --all-files`, `ruff`, `black --check`, `isort --check` and `mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip` are clean. Frontend: `npm ci`, `lint` (Oxlint), `build` (`tsc` 7 + vite) and `test:coverage` -> **78 passed (10 files)**. **Nothing is broken on `staging`.**
- Playwright E2E, visual and docker-integration jobs were **not run** in the sandbox (the proxy blocks browser downloads and there is no Docker). CI runs them.
- Security: `uvx pip-audit --path .venv/lib/python3.12/site-packages`; `npm -C frontend audit`.
- Outdated: `uv lock --upgrade --dry-run`, `uv pip list --outdated`, `npm -C frontend outdated`.

### Security findings
**`npm -C frontend audit`** -- **0 vulnerabilities**, before and after.

**`pip-audit`** -- **5 findings in 1 package**, the same before and after. Nothing new this week:

| Package | Version | Fix | Resolution |
|---|---|---|---|
| `chromadb` | 1.5.9 (latest on PyPI) | none upstream | Not fixable. PYSEC-2026-311, -3813, -3814, -3815 concern the HTTP server. This project only uses the embedded `PersistentClient`. |

### Dependency updates
**Python** (`uv.lock` only, `pyproject.toml` unchanged, one batched `uv lock --upgrade-package ...`; no package outside the list moved, no packages added or removed; `uv pip check` clean):
- langchain/langgraph set: `langchain` 1.5.2->1.5.3, `langchain-core` 1.8.5->**1.9.2**, `langgraph` 1.2.25->**1.3.0**, `langchain-openai` 1.8.5->1.8.8, `langchain-google-genai` 4.5.4->4.6.0. `langsmith` stays at 0.14.17: langchain-core 1.9.2 still accepts it, so the 0.16 jump is not forced.
- LLM clients: `openai` 3.62.2->3.66.0, `google-genai` 3.6.1->3.8.0, `httpx2`/`httpcore2` 2.17.0->2.18.1 (their transport, moved together), `ollama` 0.6.5, `google-auth` 2.63.4.
- Ingestion: `docling`/`docling-slim` 2.156.0->2.157.0, `docling-core` 2.109.0->2.110.0, `docling-parse` 7.28.0->7.29.0, `doclang` 0.10.1->0.11.0 (moves with docling-core), `transformers` 5.25.1->5.27.0, `huggingface-hub` 2.5.0->2.6.0, `hf-xet` 1.8.2, `pypdf` 7.2.0->7.3.1, `rapidocr` 3.10.1, `marko` 2.2.6.
- Server and other: `fastapi` 0.165.0->0.166.0 (starlette stays 1.10.0), `uvicorn` 0.55.0->0.56.0 with `uvloop` 0.23.0->0.24.0 (its `[standard]` extra), `opentelemetry-*` 1.45.3->1.46.1 / 0.66b3->0.67b1, `protobuf` 7.37.0, `sqlalchemy` 2.1.10, `pydantic-settings` 2.16.4, `filelock` 4.4.1, `idna` 3.21, `mmh3`, `regex`, `platformdirs`, `python-discovery`, `mail-parser`, `cuda-bindings`, `nvidia-nvjitlink`.
- Dev: `black` 26.10.1->26.12.0 (no formatting changes: `black --check` still clean), `virtualenv` 21.17.1.

**Frontend**: `oxlint` 1.96.0->**1.97.0** (exact pin kept and moved on purpose). As last week, `npm install` dropped the `libc` fields of the eight `@oxlint/binding-linux-*` lockfile entries; they were restored from the old lockfile, so `npm ci` still installs only the matching glibc/musl binary (checked: only `binding-linux-x64-gnu` installed). Note: 1.97 no longer prints a summary line when there are no findings. A planted unused variable was still reported (exit 1), so the rules still run. Left to Dependabot: `vite` (#236), `@testing-library/user-event` (#215), `@testing-library/jest-dom` (#225), `@playwright/test` (#214).

### Major versions and 0.x minors - flagged, NOT applied
| Package | Current | Available | Why held back |
|---|---|---|---|
| `cryptography` (transitive, via `google-auth`) | 50.0.2 | 51.0.1 | Major. pip-audit flags nothing in 50.0.2; google-auth 2.63.4 does not require 51 |
| `httpx` (via chromadb, langchain-core, mistralai, ollama, docling; dev dependency) | 0.28.1 | 0.29.0 | 0.x minor (may break). Used by everything except openai/google-genai. Needs a deliberate check |
| `langsmith` (+ `zstandard` 0.25->0.26, `uuid-utils` 0.19->0.20/1.3) | 0.14.17 | 0.16.10 | 0.x minor, not required by langchain-core 1.9.2. Its transitive 0.x deps move with it |
| `typer` (via chromadb, docling-core) | 0.26.8 | 0.29.3 (0.27.3 resolvable) | 0.x minor, CLI-only for those packages |
| `semchunk`, `tenacity`, `tree-sitter`, `mpmath`, CUDA/`nvidia-*` libraries | various | various | Not resolvable: upstream packages (docling, torch, langchain) still cap them |
| `@testing-library/jest-dom` | 7.0.1 | 8.0.0 | Dependabot #225, CI green. The owner decides |
| `@playwright/test` | 1.64.1 (pinned) | 1.65.2 | Not a major, but needs the Docker image tag and baselines raised together (#214) |

Earlier blockers re-checked: docling 4 / docling-ibm-models 4, pillow 13, langchain-docling 3, openai 3, huggingface-hub 2, oauthlib 4 (applied 2026-11-26) and TypeScript 7 (applied with the Oxlint switch) are all in place, none is blocked any more.

### Observation
`.pre-commit-config.yaml` pins hook revisions `black` 26.1.0 and `isort` 7.0.0, while the project venv (used by the separate CI `black`/`isort` steps) has black 26.12.0 and isort 9.0.2. Both agree on the code today. A `pre-commit autoupdate` would align them; not done here because it is a tooling change outside dependency maintenance.

### Owner attention
- **#236 and #215 are green and look safe to merge.** #225 (jest-dom 8, major) is also green.
- **#214** still needs the manual fix described above (better to target 1.65.2 directly).
- `chromadb` 1.5.9 is still the only pip-audit finding, with no upstream fix.

### Post-change verification
`uv sync`; `pytest -n auto` **753 passed**. `pre-commit run --all-files`, `ruff`, `black --check`, `isort --check` and `mypy` are clean; `uv pip check` reports all packages compatible. Imports of `langchain`, `langchain_core` 1.9.2, `langgraph` 1.3.0, `langchain_openai`, `langchain_google_genai`, `langchain_mistralai`, `langchain_ollama`, `langchain_chroma`, `langchain_text_splitters`, `fastapi`, `transformers` 5.27.0, `docling` (incl. `DocumentConverter`), `chromadb`, `openai` 3.66.0, `google.genai`, `httpx2`, `pypdf`, `api.main` and `graph.graph` work. Frontend: `npm ci`, `lint`, `build` and `test:coverage` (**78 passed, 10 files**) are clean, `npm ls` is clean and `npm audit` reports **0 vulnerabilities**. `pip-audit` is unchanged (5 in `chromadb`).
**Not verified here:** live LLM/embedding calls with real keys; a docling re-ingestion with 2.157 (the search index is unaffected until re-ingestion); CI's e2e/visual/docker jobs.
Changed files: `uv.lock`, `frontend/package.json`, `frontend/package-lock.json`, `docs/maintenance.md`. No environment variables added, so `.env.example` is unchanged.

---

## 2026-12-02

> **Open PRs (`gh api repos/eikrad/Radiationsafety/pulls`):** all Dependabot and all targeting `staging`. None of their packages is touched here. CI per head commit (`check-runs`):
> - **#234** `vite` 8.3.8 -> 8.4.0 (minor) -- all 8 checks green (incl. visual, e2e, docker). Looks safe to merge. 8.4.1 is already out, so Dependabot will rebase it or open a follow-up.
> - **#215** `@testing-library/user-event` 14.6.9 -> 14.6.10 (patch) -- all 8 checks green, safe to merge. 14.6.14 is out.
> - **#225** `@testing-library/jest-dom` 7.0.1 -> 8.0.0 (**major**) -- all 8 checks green, so CI raises no objection. The owner decides.
> - **#214** `@playwright/test` 1.64.1 -> 1.65.1 -- **`visual` still fails** (so `test` fails). The job log says: "current: mcr.microsoft.com/playwright:v1.64.0-noble, required: v1.65.1-noble". The PR is not mergeable as is. It needs the image tag raised in `ci.yml` and in the `test:visual:*` scripts in `frontend/package.json`, plus probably new baselines. 1.65.2 is now the latest version.

### Checks performed
- `git fetch origin staging`; branch `claude/modest-faraday-c12sgw` created from `origin/staging` (`4dcd318`, "build(frontend): upgrade TypeScript to 7"). No remote copy of the branch existed.
- Recent CI: `staging` push run #855 on `4dcd318` **success**. Dependabot update jobs #116-#118 (Nov 30) succeeded. Weekly Security Audit #19 on `master` (Nov 30) **success**. No open `security-audit` issue.
- Baseline **before changes** (mirrors `ci.yml`, Node 22.23.5, Python 3.12, uv 0.11.32): `uv sync`; `uv run pytest tests/ -n auto` -> **753 passed**. `pre-commit run --all-files`, `ruff`, `black --check`, `isort --check` and `mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip` are clean. Frontend: `npm ci`, `lint` (Oxlint, 0 diagnostics), `build` (`tsc` 7 + vite) and `test:coverage` -> **78 passed (10 files)**. **Nothing is broken on `staging`.** The TypeScript 7 / Oxlint switch from 2026-11-26 is fine.
- Playwright E2E, visual and docker-integration jobs were **not run** in the sandbox, because the proxy blocks browser downloads and there is no Docker. CI runs them.
- Security: `uvx pip-audit --path .venv/lib/python3.12/site-packages` (pip-audit 2.10.1); `npm -C frontend audit`. **No Rust part** (no `Cargo.toml`), so `cargo audit` does not apply.
- Outdated: `uv lock --upgrade --dry-run`, `npm -C frontend outdated`.

### Security findings
**`npm -C frontend audit`** -- **0 vulnerabilities**, before and after.

**`pip-audit`** -- **5 findings in 1 package**, the same before and after. Nothing new this week:

| Package | Version | Fix | Resolution |
|---|---|---|---|
| `chromadb` | 1.5.9 (latest on PyPI) | none upstream | Not fixable. PYSEC-2026-311, -3813, -3814, -3815 concern the HTTP server. This project only uses the embedded `PersistentClient`. |

Carry-over items re-checked: the docling, Pillow, soupsieve, filelock, oauthlib and virtualenv advisories were all cleared on 2026-11-26 and have not come back. `soupsieve` 4.1.4, `filelock` 4.3.2 and `virtualenv` 21.15.14 move up another patch this week.

### Dependency updates
**Python** (`uv.lock` only, `pyproject.toml` unchanged, one batched `uv lock --upgrade-package ...`. No package outside the list moved, apart from two new transitive packages):
- langchain/langgraph set: `langchain-core` 1.8.4->1.8.5, `langgraph` 1.2.24->1.2.25, `langchain-google-genai` 4.5.3->4.5.4. `langsmith` stays at 0.14.17, because langchain-core 1.8.5 does not require 0.16.
- LLM clients: `openai` 3.60.0->3.62.2, `httpx2`/`httpcore2` 2.16.2->2.17.0 (the transport of openai 3 / google-genai 3), `ollama` 0.6.3->0.6.4, `google-auth` 2.63.1->2.63.2.
- Ingestion: `docling`/`docling-slim` 2.154.0->2.156.0, `docling-core` 2.108.0->2.109.0, `transformers` 5.24.1->5.25.1, `lxml` 6.1.3->6.2.1, `pandas` 3.1.1->3.1.2, `soupsieve` 4.1.4, `filelock` 4.3.2. **New transitive packages:** `kernels` 0.19.1 (Hugging Face kernel hub, now a dependency of transformers 5.25) and `tomlkit` 0.15.3 (needed by `kernels`). Both are pure loaders and are not imported by project code.
- Server and other: `uvicorn` 0.54.0->0.55.0, `grpcio` 1.85.4->1.86.0, `opentelemetry-*` 1.45.2->1.45.3 / 0.66b2->0.66b3, `bcrypt` 5.1.0, `mail-parser` 4.13.0, `xlsxwriter` 3.3.5, `regex`, `platformdirs`, `python-discovery`.
- Dev: `coverage` 7.18.0, `faker` 40.69.0, `virtualenv` 21.15.14.

**Frontend** (`package.json` floors raised to the lockfile, no range widened): `@vitejs/plugin-react` 6.3.0->6.3.1 (with `@rolldown/pluginutils` 1.1.1; it still uses the existing `vite` 8.3.8). `oxlint` 1.95.0->**1.96.0**: the exact pin is kept and moved on purpose. Its output is identical: 0 diagnostics, 15 rules, 34 files. `npm install` dropped the `libc` fields of the eight `@oxlint/binding-linux-*` entries from the lockfile, although the registry still lists them. They were restored from the old lockfile, so `npm ci` still installs only the matching glibc/musl binary. `npm ls` is clean. Left to Dependabot: `vite` (#234), `@testing-library/user-event` (#215), `@testing-library/jest-dom` (#225) and `@playwright/test` (#214; pinned for the visual snapshots).

### Major versions and 0.x minors - flagged, NOT applied
| Package | Current | Available | Why held back |
|---|---|---|---|
| `cryptography` (transitive, via `google-auth`) | 50.0.2 | 51.0.0 | **New major this week.** pip-audit flags nothing in 50.0.2. Comes in when `google-auth` needs it, or by owner decision |
| `httpx` (via chromadb, langchain-core, mistralai, ollama, langgraph-sdk, docling; dev dependency) | 0.28.1 | 0.29.0 | **New 0.x minor** (may break). Used by everything except openai/google-genai. Needs a deliberate check together with those clients |
| `langsmith` | 0.14.17 | 0.16.6 | 0.x minor, not required by `langchain-core` 1.8.5 |
| `typer` (via chromadb, docling-core) | 0.26.8 | 0.29.3 (0.27.3 resolvable) | 0.x minor, CLI-only for those packages |
| `uuid-utils` (via langchain-core/langsmith) | 0.19.0 | 0.20.0 / 1.3.0 | 0.x minor / major, transitive. Moves with the langsmith upgrade |
| `@testing-library/jest-dom` | 7.0.1 | 8.0.0 | Dependabot #225, CI green. The owner decides |
| `@playwright/test` | 1.64.1 (pinned) | 1.65.2 | Not a major, but it needs the Docker image tag and baselines raised together (#214) |

### Owner attention
- **#234 and #215 are green and look safe to merge.** #225 (jest-dom 8, major) is also green.
- **#214** needs a manual fix: raise the image tag `v1.64.0-noble` -> `v1.65.x-noble` in `ci.yml` and `frontend/package.json`, then `npm -C frontend run test:visual:update`. Better to target 1.65.2 directly.
- `chromadb` 1.5.9 is still the only pip-audit finding, with no upstream fix.

### Post-change verification
`uv sync`; `pytest -n auto` **753 passed**. `pre-commit run --all-files`, `ruff`, `black --check`, `isort --check` and `mypy` are clean. Imports of `langchain`, `langchain_core` 1.8.5, `langgraph`, `langchain_openai`, `langchain_google_genai`, `langchain_mistralai`, `langchain_ollama`, `langchain_chroma`, `langchain_text_splitters`, `fastapi`, `transformers` 5.25.1, `docling` (incl. `DocumentConverter`), `chromadb`, `openai` 3.62.2, `httpx2`, `api.main` and `graph.graph` work. Frontend: `npm ci`, `lint`, `build` and `test:coverage` (**78 passed, 10 files**) are clean, and `npm audit` reports **0 vulnerabilities**. `pip-audit` is unchanged (5 in `chromadb`).
**Not verified here:** live LLM/embedding calls with real keys; a docling re-ingestion with 2.156 (the patch-level chunking change is not expected to matter, and the search index is unaffected until re-ingestion); CI's e2e/visual/docker jobs.
Changed files: `uv.lock`, `frontend/package.json`, `frontend/package-lock.json`, `docs/maintenance.md`. No environment variables added, so `.env.example` is unchanged.

---

## 2026-11-26 -- major updates (owner decision on #229)

The owner approved the majors flagged on 2026-11-25. They were applied on top of #229. Only `typescript` 7 is still blocked.

### Applied
- `langchainhub` **removed** (imported nowhere). That unblocks `packaging` 24.2->26.4 and `virtualenv` 21.15.13 (the dev-only security fix).
- docling family: `docling`/`docling-slim` 2.120.3->2.154.0, `docling-core` 2.108.0, `docling-ibm-models` 3.14->4.0.5, `docling-parse` 7.28.0, `langchain-docling` 2.0.0->3.0.0.
- `langchain-google-genai` 4.4.3->4.5.3 with `google-genai` 2.34.0->3.6.1; `openai` 2.53.0->3.60.0 (`langchain-openai` 1.8.5 supports it); `pypdf` 6.21.4->7.2.0; `huggingface-hub` 1.33.0->2.5.0; `pillow` 13.0.0.
- Transitive majors: `filelock` 4.3.1, `soupsieve` 4.1.3, `oauthlib` 4.0.1, `kubernetes` 37.0.3, `multidict` 7.2.1, `websockets` 17.4, `python-dateutil` 4.0.0, `xxhash` 4.1.0, and `isort` 9.0.2 (dev).
- `pyproject.toml` floors: `docling>=2.153.0`, `langchain-docling>=3.0.0`, `langchain-google-genai>=4.5.0`, `pypdf>=7.0.0`. `.github/dependabot.yml` no longer lists `langchainhub`.

### Code changes forced by openai 3 / google-genai 3
Both SDKs now send with **`httpx2`** instead of `httpx`. ollama, mistral and chromadb still use `httpx`.
- `graph/answering.py` `_is_timeout` and `eval/run_eval.py` `_is_connection_error` only knew `httpx` exception classes. A bare `httpx2` timeout was no longer named `TimedOut`, and an eval question whose Scaleway connection dropped was not tried again. Both now accept `httpx2` too, test-first (two new tests).
- `tests/test_llm_factory.py` faked Scaleway by patching `httpx.Client.send`. Under openai 3 that patch no longer took effect and seven tests reached the real Scaleway API (403 with the fake key). The fakes now patch `httpx2.Client.send`.

### Ingestion regression (docling 2.120 vs 2.154, real PDFs, `ingestion._load_pdf_with_docling`)
Five PDFs: `Udarbejdelse af en sikkerhedsvurdering`, `Brug af aabne radioaktive kilder` (144 pages), `B20250138605`, GSR-2, IAEA-TECDOC-1380 (table-heavy).

| PDF | chunks old->new | words overlap | seconds old->new |
|---|---|---|---|
| Udarbejdelse af en sikkerhedsvurdering | 16->20 | 0.88 | 9->15 |
| Brug af aabne radioaktive kilder | 627->632 | 0.96 | 27->135 |
| B20250138605 | 157->156 | 0.995 | 5->6 |
| GSR-2 | 103->103 | 0.99 | 9->9 |
| TECDOC-1380 | 743->741 | 0.97 | 74->79 |

- **Nothing lost:** every one of the longest old-only stretches occurs word for word in the new output, only reordered (table cells, contents entries, hyphenation).
- **Better:** GSR-2 reading order across a page break is fixed, and the member-state table no longer repeats its title in every row. TECDOC tables keep their full titles. `Brug af aabne...` gains a 227-word passage the old version missed ("Krav til undtagelseskolli"). Hyperlink URLs are now part of the text.
- **Worse:** in `Brug af aabne...` the glossary table (Bilag A: Ordliste) takes the first definition as its column header and repeats it in each row (7 chunks instead of 2). That PDF also takes 5x as long to read.
- The search index is **not** changed by the upgrade. The new chunking only applies to a full re-ingestion and to uploads through the app. `ingestion.py --reembed-from` copies stored chunks and does not re-parse. Re-ingesting changes chunk texts, which matters for eval labels tied to index chunks.

### pypdf 7 (all 27 local PDFs)
Page counts, metadata titles and attachments are identical. Text differs on many pages, but **only in whitespace** (GSR-3: 471/471 pages identical once whitespace is removed). pypdf text only feeds the opt-in fallback and the first-page title/version heuristics.

### Security
`pip-audit`: **93 findings in 8 packages -> 5 in 1** (`chromadb` 1.5.9, no upstream fix, embedded `PersistentClient` only). npm unchanged (0).

### Verification
`uv run pytest tests/ -n auto` **751 passed** (749 + 2 new). `ruff`, `black --check`, `isort --check` (isort 9), `mypy` and `pre-commit run --all-files` are clean. The huggingface-hub 2 run reused the existing HF cache (docling layout models, MiniLM tokenizer) without re-downloading or migrating it.
**Not verified here:** a live Gemini/Scaleway call with real keys (`.env` is the owner's to load); CI's e2e/visual/docker jobs.

### Still blocked
- `typescript` 7.0.2: `typescript-eslint` 8.74 (also canary 8.74.1-alpha) declares `typescript <6.1`. TS 7 exports only `./unstable/*` APIs, so the parser cannot run on it. Option under consideration: replace ESLint with Oxlint, which covers today's rules natively plus the React Compiler rules via `jsPlugins`.

---

## 2026-11-25

> **Open PRs (verified via `mcp__github__list_pull_requests`):** Dependabot #225 (`@testing-library/jest-dom` 7.0.1 -> 8.0.0, **major**), #215 (`@testing-library/user-event` 14.6.9 -> 14.6.10), #214 (`@playwright/test` 1.64.1 -> 1.65.1), all targeting `staging`. Those packages were **not duplicated** here. CI status of each (`get_check_runs`):
> - **#225** -- all 8 checks green (incl. visual and e2e). The jest-dom major does not break the 78 unit tests; looks safe to merge from the CI side.
> - **#215** -- all 8 checks green; patch release, safe to merge. (14.6.13 is out, Dependabot will follow.)
> - **#214** -- **`visual` fails** (so `test` fails): Playwright refuses to run in the `mcr.microsoft.com/playwright:v1.64.0-noble` container ("required: v1.65.1-noble"). As predicted last week, the PR needs the image tag in `ci.yml` and the `test:visual:*` scripts in `frontend/package.json` raised to `v1.65.1`, and probably new baselines (`npm -C frontend run test:visual:update`). Not mergeable as is.

### Checks performed
- `git fetch origin staging`; branch `claude/modest-faraday-upd44z` (no remote copy existed) reset to `origin/staging` (`9adedcb`).
- Recent CI (`mcp__github__actions_list`): `staging` push run #841 on `9adedcb` **success** (#839 was cancelled by the next merge, normal concurrency behaviour). The only red run this week was PR run #834 on `feat/geus-external-scoring`, fixed in that branch before merge (#838 green). `master`: Weekly Security Audit runs #16-#18 (Nov 9/16/23) **success**. No open `security-audit` issue.
- Baseline **before changes** (mirrors `ci.yml`, Node 22.23.5, Python 3.12): `uv sync`; `uv run pytest tests/ -n auto` -> **749 passed** (up from 629: new eval tests); `ruff`, `black --check`, `isort --check`, `mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip`, `pre-commit run --all-files` clean. Frontend `npm ci`, `lint`, `build`, `test:coverage` -> **78 passed (10 files)**. **Nothing broken on `staging`.**
- Playwright E2E, visual and docker-integration jobs are not run in the sandbox (no browser download, no Docker). CI runs them.
- Security: `pip-audit --path .venv/lib/python3.12/site-packages`; `npm -C frontend audit`.
- Outdated: `uv lock --upgrade --dry-run`, `npm -C frontend outdated`.

### Security findings

**`npm -C frontend audit`** -- **0 vulnerabilities**, before and after.

**`pip-audit`** -- **93 known vulnerabilities in 8 packages**, unchanged before and after; the same set as 2026-11-18, no new package affected. None is fixable without a major version or a dependency removal:

| Package | Version | Fix | Resolution |
|---|---|---|---|
| `pillow` (transitive) | 12.3.0 | 13.0.0 (**major**), 42 ids | Not applied. Only decodes locally supplied PDFs/page images during ingestion. |
| `docling` / `docling-slim` | 2.120.3 | 2.131+ (latest 2.153.0) | Not applied: needs `docling-ibm-models` 4 and `langchain-docling` 3 (majors). Still an **owner decision**. |
| `filelock` (transitive) | 3.32.3 | 4.x (**major**), 12 ids | Not applied; HF/torch cache locking, no untrusted input. |
| `soupsieve` (transitive) | 2.10 | 3.0.2 / 4.x (**major**), 3 ids | Not applied; via `beautifulsoup4` <- `docling-slim`, selectors are docling's own. |
| `oauthlib` (transitive) | 3.3.1 | 4.0.x (**major**), 3 ids | Not applied; via `kubernetes` <- `chromadb`, no OAuth server code. |
| `virtualenv` (dev) | 21.14.5 | 21.14.7+ | Still blocked: needs `packaging >= 26.3`, capped `< 25` by the unused `langchainhub`. Dev tooling only. |
| `chromadb` | 1.5.9 | none upstream | Not fixable; embedded `PersistentClient` only, no HTTP server. |

### Dependency updates
**Python** (`uv.lock` only, `pyproject.toml` unchanged, one batched `uv lock --upgrade-package ...`, no other package moved):
- langchain/langgraph set together: `langchain` 1.5.1->1.5.2, `langchain-core` 1.8.3->1.8.4, `langchain-classic` 1.0.8->1.1.0, `langchain-chroma` 1.1.0->1.2.0, `langchain-ollama` 1.1.0->1.2.0, `langchain-openai` 1.8.2->1.8.5 (still on `openai` 2.53), `langchain-text-splitters` 1.1.3->1.2.0, `langchain-protocol` 0.0.22, `langgraph` 1.2.22->1.2.24, `langgraph-prebuilt` 1.1.2->1.1.3.
- `fastapi` 0.164.0->0.165.0, `pydantic` 2.14.3->2.14.4 / `pydantic-core` 2.50.5, `transformers` 5.23.0->5.24.1 (still on `huggingface-hub` 1.33), `redis` 8.1.0->8.2.0, `google-auth` 2.63.1, `grpcio` 1.85.4, `pyyaml` 6.0.4, `certifi` 2026.11.20, `charset-normalizer` 3.5.3, `jsonpatch` 1.48, `xlsxwriter` 3.3.4, `regex`, `platformdirs`, `python-discovery`, `durationpy` 0.12, `librt` 0.17.0, `cuda-pathfinder`.
- Dev: `ruff` 0.17.6, `coverage` 7.17.5, `faker` 40.63.0.
- Held back: `langchain-google-genai` 4.4.3 (4.5.x needs `google-genai` 3, major); `langsmith` 0.14.17 (0.16 is a 0.x minor and not required by `langchain-core` 1.8.4).

**Frontend** (`package.json` floors raised to the lockfile, no range widened): `@typescript-eslint/eslint-plugin` + `@typescript-eslint/parser` 8.73.0->8.74.0 (together; peer range still `typescript <6.1`), `vitest` + `@vitest/coverage-v8` 5.1.1->5.1.2 (together, `vite` 8.3.8 deduped), `@types/react` 19.3.0->19.3.3, `@axe-core/playwright` 4.14.0->4.14.1 (uses the existing `playwright-core` 1.64.1, so it does not interfere with #214). `npm ls` clean. `@playwright/test`, `@testing-library/user-event` and `@testing-library/jest-dom` left to Dependabot.

### Major versions - flagged, NOT applied
| Package | Current | Available | Why held back |
|---|---|---|---|
| `docling` family (`docling-ibm-models`, `langchain-docling`) | 2.120.3 / 3.14.0 / 2.0.0 | 2.153.0 / 4.0.5 / 3.0.0 | Majors in the chain; clears the docling, Pillow and soupsieve advisories. Needs an ingestion regression run on real PDFs |
| `google-genai` (via `langchain-google-genai` 4.5.2) | 2.34.0 | 3.6.1 | Major; Gemini embeddings/LLM path, needs a live-key smoke test |
| `huggingface-hub` | 1.33.0 | 2.4.0 | **New major this week**; used by `transformers`/docling model downloads. Comes with the docling upgrade at the earliest |
| `pillow` | 12.3.0 | 13.0.0 | Major; comes with the docling upgrade |
| `pypdf` | 6.21.4 | 7.1.1 | Major; used for PDF loading |
| `openai` | 2.53.0 | 3.59.0 | Major; Scaleway/OpenAI-compatible client, `langchain-openai` 1.8.5 still accepts 2.x |
| `soupsieve`, `filelock`, `oauthlib`, `kubernetes`, `multidict`, `websockets`, `python-dateutil`, `xxhash`, `isort` (dev) | -- | 4 / 4 / 4 / 37 / 7 / 17 / 4 / 4 / 9 | Majors, no reachable CVE driving them |
| `packaging` | 24.2 | 26.x | Blocked by `langchainhub` |
| `typer` | 0.26.8 | 0.27.3 | 0.x minor |
| `typescript` | 6.0.3 | 7.0.2 | Major; `typescript-eslint` 8.74.0 still declares `typescript <6.1.0` |
| `@testing-library/jest-dom` | 7.0.1 | 8.0.0 | Dependabot #225, CI green -- owner decides |

### Owner attention
- **`langchainhub` is still unused** (no import anywhere) and its `packaging < 25` cap still blocks the dev-only `virtualenv` fix. Removing it is a one-line `pyproject.toml` change plus `uv lock`.
- **#214** fails CI exactly as predicted; it needs the visual image tag bumped to `v1.65.1-noble` (in `ci.yml` and `frontend/package.json`) and possibly new baselines.
- The docling chain (and with it Pillow/soupsieve/filelock/`huggingface-hub` 2) keeps growing further behind; it is the main source of the 93 pip-audit findings.

### Post-change verification
`uv sync`; `pytest -n auto` **749 passed**; `ruff`, `black --check`, `isort --check`, `mypy`, `pre-commit run --all-files` clean; imports of `langchain`, `langchain_core` 1.8.4, `langgraph`, `langchain_openai`, `langchain_google_genai`, `langchain_mistralai`, `langchain_ollama`, `langchain_chroma`, `langchain_text_splitters`, `fastapi` 0.165.0, `transformers` 5.24.1, `docling`, `chromadb`, `api.main`, `graph.graph` OK. Frontend `npm ci`, `lint`, `build`, `test:coverage` (**78 passed, 10 files**) clean; `npm audit` **0 vulnerabilities**. `pip-audit` unchanged (93 in 8 packages). Changed files: `uv.lock`, `frontend/package.json`, `frontend/package-lock.json`, `docs/maintenance.md`; no env vars added.

---

## 2026-11-18

> **Open PRs (verified via `mcp__github__list_pull_requests`):** Dependabot #213 (`jsdom` 31.0.0 -> 31.0.1), #214 (`@playwright/test` 1.64.1 -> 1.65.0), #215 (`@testing-library/user-event` 14.6.9 -> 14.6.10), all targeting `staging`. Those three packages were **not duplicated** here. Note for #214: the `visual` CI job runs in `mcr.microsoft.com/playwright:v1.64.0-noble` and the `test:visual:*` scripts use the same tag, so #214 also needs the image tag raised to `v1.65.0` and probably new screenshot baselines (`npm -C frontend run test:visual:update`) before it can go green.

### Checks performed
- `git fetch origin staging`; branch `claude/modest-faraday-ldn9fh` reset to `origin/staging` (`304f566`).
- Recent CI on `staging` (`mcp__github__actions_list`): run #809 on `304f566` **success**.
- Baseline **before changes** (mirrors `ci.yml`, Node 22.23.5, Python 3.12): `uv sync`; `uv run pytest tests/ -n auto` -> **629 passed**; `ruff`, `black --check`, `isort --check`, `mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip` clean. Frontend `npm ci`, `lint`, `build`, `test:coverage` -> **78 passed (10 files)**. **Nothing broken on `staging`.**
- Playwright E2E, visual and docker-integration jobs are not run in the sandbox (the proxy blocks the browser CDN and there is no Docker). CI runs them.
- Security: `pip-audit --path .venv/lib/python3.12/site-packages`; `npm -C frontend audit`; root `npm audit` (the root `package-lock.json` is empty, 0 packages).
- Outdated: `uv lock --upgrade --dry-run`, `npm -C frontend outdated`.

### Security findings

**`npm -C frontend audit`** -- baseline **8 moderate**, all the dev-only `minimatch` chain (GHSA-g3hv-75wg-m249, DoS via glob amplification) known since 2026-11-04. **Fixed this week:** `eslint` 10.15.0 and `typescript-eslint` 8.73.0 now accept `minimatch` 11, so the minor bumps below pull `minimatch` 10.2.6 -> 11.0.9 (and `@eslint/config-array` 0.23.6, `brace-expansion` 5.0.13). After: **0 vulnerabilities**. No `overrides` and no `--force` needed.

**`pip-audit`** -- **93 known vulnerabilities in 8 packages**, unchanged before and after (none fixable without a major version or a dependency removal):

| Package | Version | Fix | Resolution |
|---|---|---|---|
| `pillow` (transitive) | 12.3.0 | 13.0.0 (**major**), 42 ids | Not applied. Only decodes locally supplied PDFs/page images during ingestion. |
| `docling` / `docling-slim` | 2.120.3 | 2.131+ (latest 2.150.1) | Not applied: needs `docling-ibm-models` 4 and `langchain-docling` 3 (majors). **Owner decision: try it with a real ingestion run.** |
| `filelock` (transitive) | 3.32.3 | 4.2.1 (**major**), 12 CVE ids | Not applied; HF/torch cache locking, no untrusted input. |
| `soupsieve` (transitive) | 2.10 | 3.0.2 / 4.0.0 (**major**), **new this week**: CVE-2026-126190, -126191, -126193 | Not applied. Via `beautifulsoup4` <- `docling-slim`; CSS selectors come from docling's own code, not from users. |
| `oauthlib` (transitive) | 3.3.1 | 4.0.1 (major), PYSEC-2026-4114, CVE-2026-49272 | Not applied; via `kubernetes` <- `chromadb`, no OAuth server code. |
| `virtualenv` (dev) | 21.14.5 | 21.14.10 (13 PYSEC-2026-43xx ids) | **Not fixable by a lock upgrade.** Correction to earlier entries: it *is* in `uv.lock` (dev group, via `pre-commit`). Every virtualenv >= 21.14.7 needs `packaging >= 26.3`, but the unused direct dependency `langchainhub` 0.1.21 (last release 2024) caps `packaging < 25`. Dev tooling only. See "Owner attention" below. |
| `chromadb` | 1.5.9 | none upstream | Not fixable; embedded `PersistentClient` only, no HTTP server. |

### Dependency updates
**Python** (`uv.lock` only, `pyproject.toml` unchanged, one batched `uv lock --upgrade-package ...`): `langchain` 1.5.0->1.5.1, `langchain-core` 1.8.0->1.8.3, `langchain-openai` 1.7.4->1.8.2, `langchain-mistralai` 1.1.6->1.2.0, `langgraph` 1.2.20->1.2.22, `langgraph-checkpoint` 4.3.2, `langgraph-prebuilt` 1.1.2 (the langchain/langgraph set moved together; `langchain-openai` 1.8.2 still resolves against `openai` 2.x), `fastapi` 0.162.4->0.164.0, `python-multipart` 0.0.34, `pydantic-settings` 2.16.3, `sqlalchemy` 2.1.9, `transformers` 5.23.0, `accelerate` 1.16.0, `numpy` 2.5.5, `onnxruntime` 1.32.0, `opencv-python-headless` 5.1.0.95, `grpcio` 1.85.3, `httpx2`/`httpcore2` 2.16.2, `mail-parser` 4.11.0, `regex`, `platformdirs`, `annotated-doc`, `python-discovery`, `cuda-pathfinder`, and dev tools `ruff` 0.17.5, `coverage` 7.17.3, `pytest-asyncio` 1.5.0.
Held back: `langchain-google-genai` stays at 4.4.3 because 4.5.0 requires `google-genai >= 3.2` (major, see below); `langsmith` 0.15 (0.x minor, not required by the new langchain-core).

**Frontend** (`package.json` floors raised to the lockfile, no range widened): `eslint` 10.14.0->10.15.0, `@typescript-eslint/eslint-plugin` + `@typescript-eslint/parser` 8.72.2->8.73.0 (together), `vitest` + `@vitest/coverage-v8` 5.1.0->5.1.1 (together), `eslint-plugin-react-refresh` 0.5.7->0.5.8; transitive `minimatch` 11.0.9, `@eslint/config-array` 0.23.6, `brace-expansion` 5.0.13, `tinybench` 6.2.3. `vite` 8.3.8 and `@vitejs/plugin-react` 6.3.0 were already newest. `jsdom`, `@playwright/test` and `@testing-library/user-event` left to Dependabot #213-#215 (user-event 14.6.12 is already out, Dependabot will follow).

### Major versions - flagged, NOT applied
| Package | Current | Available | Why held back |
|---|---|---|---|
| `docling` family (`docling-ibm-models`, `langchain-docling`, `docling-parse`) | 2.120.3 / 3.14.0 / 2.0.0 | 2.150.1 / 4.0.4 / 3.0.0 | Majors in the chain; clears the docling, Pillow and soupsieve advisories. Needs an ingestion regression run on real PDFs |
| `google-genai` (via `langchain-google-genai` 4.5.0) | 2.34.0 | 3.5.0 | Major; Gemini embeddings/LLM path, needs a live-key smoke test |
| `pillow` | 12.3.0 | 13.0.0 | Major; comes with the docling upgrade |
| `pypdf` | 6.21.4 | 7.1.1 | Major; used for PDF loading |
| `soupsieve` | 2.10 | 4.1.2 | Major; transitive via docling |
| `filelock`, `oauthlib`, `openai`, `kubernetes`, `multidict`, `websockets`, `python-dateutil`, `xxhash`, `isort` (dev) | -- | 4 / 4 / 3 / 37 / 7 / 17 / 4 / 4 / 9 | Majors, no reachable CVE driving them |
| `packaging` | 24.2 | 26.x | Blocked by `langchainhub` (see below) |
| `typer` | 0.26.8 | 0.27.3 | 0.x minor |
| `typescript` | 6.0.3 | 7.0.2 | Major (native compiler); typescript-eslint has no TS 7 support |

### Owner attention
- **`langchainhub` is unused.** It is declared in `pyproject.toml` (and ignored in `.github/dependabot.yml`) but nothing in the code imports it. Its `packaging < 25` cap is the only thing blocking the dev-only `virtualenv` security fix (and `packaging` 26). Removing it is a one-line `pyproject.toml` change plus `uv lock`; not done here because it is a dependency removal rather than an update.
- **#214 (`@playwright/test` 1.65)** needs the visual-test image tag in `ci.yml` and `frontend/package.json` raised to `v1.65.0` and probably new baselines.

### Post-change verification
`uv sync`; `pytest -n auto` **629 passed**; `ruff`, `black --check`, `isort --check`, `mypy`, `pre-commit run --all-files` clean; imports of `langchain`, `langchain_core` 1.8.3, `langgraph`, `langchain_openai`, `langchain_google_genai`, `langchain_mistralai`, `fastapi` 0.164.0, `docling`, `chromadb` OK. Frontend `npm ci`, `lint`, `build`, `test:coverage` (**78 passed, 10 files**) clean; `npm audit` **0 vulnerabilities** (was 8 moderate). `pip-audit` unchanged (93 in 8 packages, see table). Changed files: `uv.lock`, `frontend/package.json`, `frontend/package-lock.json`, `docs/maintenance.md`; no env vars added.

---

## 2026-11-12 (merge round: open PRs cleared)

At the owner's request every open PR was merged or closed:
- **Merged:** #210 (maintenance 2026-11-04 + 2026-11-11, rebase-merged).
- **Closed as superseded:** #203 (its commit landed via #210); #201 (the `handoff-talk-prep.md` row was already added to `docs/README.md` by #204); Dependabot #205 (`@vitest/coverage-v8` 5.1.0), #207 (`@vitejs/plugin-react`, `staging` already has 6.3.0) and #208 (`vitest` 5.1.0), all already on `staging` via #210.
- **Merged via this PR, because they conflicted with #210's lockfile:** Dependabot #202 `eslint` 10.13.0 -> 10.14.0 (minor) and #206 `jsdom` 30.1.3 -> **31.0.0 (major)**. jsdom 31 changes the canvas backend (`canvas` -> `@napi-rs/canvas`), CSS parsing and async document parsing. The frontend tests use none of the canvas APIs and don't build documents with `new JSDOM()`, so they were unaffected.

Verification: `npm -C frontend ci`, then `lint`, `build` and `test` (**78 passed, 10 files**). `npm audit` shows only the known dev-only `minimatch` advisory (moderate, via eslint/typescript-eslint), unchanged.

---

## 2026-11-11

> **Open PRs (verified via `mcp__github__list_pull_requests`):** #203 (last week's maintenance, **still unmerged**), Dependabot #202 (`eslint` 10.14.0), #205 (`@vitest/coverage-v8` 5.1.0), #206 (`jsdom` 31, major), #207 (`@vitejs/plugin-react` 6.2.1), #208 (`vitest` 5.1.0), and #201 (docs). #203 rewrites `uv.lock` and `frontend/package-lock.json`, so this branch is **stacked on #203** (rebased onto the current `staging`, `5dff328`) to avoid lockfile conflicts. #205/#207/#208 are already covered by #203. `eslint` is left to #202 and `jsdom` 31 to #206; neither is duplicated here.

### Checks performed
- `git fetch origin`; branch `claude/modest-faraday-l2vfoh` = #203's commit rebased onto `origin/staging` (clean rebase).
- Recent CI on `staging` (`mcp__github__actions_list`): run #793 on `5dff328` **success**; Dependabot update jobs succeeded.
- Baseline **before changes** (mirrors `ci.yml`): `uv sync`; `uv run pytest tests/ -n auto` -> **609 passed**; `ruff`, `black --check`, `isort --check`, `mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip` clean. Frontend `npm ci`, `lint`, `build`, `test` -> **78 passed (10 files)**. **Nothing broken on `staging`.**
- Playwright E2E, visual and docker-integration jobs are not run in the sandbox (the proxy blocks the browser CDN and there is no Docker). CI runs them.
- Security: `pip-audit --path .venv/lib/python3.12/site-packages`; `npm -C frontend audit`.
- Outdated: `uv lock --upgrade --dry-run`, `npm -C frontend outdated`.

### Security findings (none fixable without a major version, none fixed)
| Package | Version | Fix | Resolution |
|---|---|---|---|
| `pillow` (transitive) | 12.3.0 | 13.0.0 (**major**), ~40 CVE/PYSEC ids | Not applied. Only decodes locally supplied PDFs/page images during ingestion. |
| `docling` / `docling-slim` | 2.120.3 | 2.131+ (latest 2.150.0) | Not applied: needs `docling-ibm-models` 4 and `langchain-docling` 3 (majors). Needs an ingestion regression run on real PDFs. |
| `filelock` (transitive) | 3.32.3 | 4.2.1 (**major**), 12 CVE ids (6 more than last week) | Not applied; HF/torch cache locking, no untrusted input. |
| `oauthlib` (transitive) | 3.3.1 | 4.0.1 (major), PYSEC-2026-4114 + **new** CVE-2026-49272 | Not applied; via `kubernetes` <- `chromadb`, no OAuth server code. |
| `virtualenv` | 21.14.5 | 21.14.9, **new** CVE-2026-113714 | Dev tooling only (installed by `pre-commit`), not a project dependency in `uv.lock`. |
| `chromadb` | 1.5.9 | none upstream | Not fixable; embedded `PersistentClient` only, no HTTP server. |
| `minimatch` (npm, dev, transitive) | 10.2.6 | >= 11.0.1 (GHSA-g3hv-75wg-m249, moderate) | Unchanged: `eslint` 10.x and `typescript-eslint` 8.72.2 (newest) still depend on `^10`. `npm audit fix --force` would downgrade eslint to 9 and was rejected. Lint tooling only. |

### Dependency updates (on top of #203)
**Python** (`uv.lock` only, `pyproject.toml` unchanged, one batched `uv lock --upgrade-package ...`): `langchain` 1.4.9->1.5.0, `langchain-core` 1.7.5->1.8.0, `langchain-google-genai` 4.4.2->4.4.3, `langchain-protocol` 0.0.21, `langgraph` 1.2.19->1.2.20, `langgraph-sdk` 0.4.12->0.4.14 (the langchain set moved together; `langchain-openai` 1.7.4 resolves against the new core), `pydantic` 2.14.3 + `pydantic-core` 2.50.4 (together), `fastapi` 0.162.0->0.162.4, `transformers` 5.22.2, `google-auth` 2.62.2, `jiter` 0.19.0, `jsonpatch` 1.47, `jsonpointer` 3.12, `pypdfium2` 5.15.2, `regex`, `click`, `ormsgpack`, `pybase64`, `tree-sitter`, `markdown-it-py`, CUDA/NVIDIA wheels, and dev tools `ruff` 0.17.4, `coverage` 7.17.2, `faker` 40.54.0.

**Frontend** (`package.json` floors raised to the lockfile): `@typescript-eslint/eslint-plugin` + `@typescript-eslint/parser` 8.72.1->8.72.2 (together), `vite` 8.3.5->8.3.8 (brings `rolldown` 1.2.19), `@vitejs/plugin-react` 6.2.1->6.3.0, `@testing-library/user-event` 14.6.9. `@playwright/test` stays pinned at 1.64.1 because the visual-test Docker image tag and screenshot baselines are tied to it.

### Deliberately held back (0.x minors / majors) - flagged, NOT applied
`docling` family 2.150 (with `docling-ibm-models` 4, `langchain-docling` 3, `docling-parse` 7.25) - **owner decision: try it with a real ingestion run**, it clears the docling and Pillow advisories. Also `pillow` 13, `filelock` 4, `oauthlib` 4, **`google-genai` 3 (new major this week)**, **`pypdf` 7 (new major this week, used for PDF loading)**, `openai` 3, `kubernetes` 37, `isort` 9, `multidict` 7, `websockets` 17, `python-dateutil` 4, `soupsieve` 4, `xxhash` 4, `typer` 0.26->0.27 (0.x minor). Frontend: `typescript` 6->7 (typescript-eslint has no TS 7 support), `jsdom` 31 (Dependabot #206), `@playwright/test` 1.65 (needs new visual baselines and CI image tag).

### Post-change verification
`uv sync`; `pytest` **609 passed**; `ruff`, `black --check`, `isort --check`, `mypy`, `pre-commit run --all-files` clean; imports of `langchain`, `langchain_core` 1.8.0, `langgraph`, `langchain_google_genai`, `langchain_openai`, `fastapi`, `docling` OK. Frontend `npm ci`, `lint`, `build`, `test:coverage` (**78 passed**) clean; `npm audit` unchanged (9 moderate, all the `minimatch` chain above).

---

## 2026-11-04

> **Open PRs (verified via `mcp__github__list_pull_requests`):** #202 (Dependabot, `eslint` 10.13.0 -> 10.14.0) and #201 (docs index). `eslint` is already proposed in #202 and was **not duplicated** here.

### Checks performed
- `git fetch origin`; branch `claude/modest-faraday-9i7142` reset to `origin/staging` (`164906b`).
- Baseline **before changes**: `uv sync --all-extras`; `uv run pytest tests/ -n auto` -> **609 passed**; frontend `npm ci`, `test` (78 passed), `lint`, `build` clean. **Nothing broken on `staging`.**
- Playwright E2E not run in the sandbox (proxy blocks the browser CDN); CI runs it.
- Security: `pip-audit --path .venv/lib/python3.12/site-packages`; `npm -C frontend audit`.
- Outdated: `uv lock --upgrade --dry-run`, `npm -C frontend outdated`.

### Security findings (none fixable without a major version)
| Package | Version | Fix | Resolution |
|---|---|---|---|
| `pillow` (transitive) | 12.3.0 | 13.0.0 (**major**), ~40 PYSEC/CVE ids | **Not applied.** Only reachable with the docling major below; Pillow only decodes locally supplied PDFs/page images during ingestion. |
| `docling` / `docling-slim` | 2.120.3 | 2.147.0 | **Not applied**: needs `docling-ibm-models` 4 (major) and `langchain-docling` 3 (major). Needs an ingestion regression run on real PDFs. |
| `filelock` (transitive) | 3.32.3 | 4.2.1 (**major**), 6 CVE ids | **New this week.** Not applied; file locking by the HF/torch cache, no untrusted input. |
| `oauthlib` (transitive) | 3.3.1 | 4.0.0 (major) | Not applied; via `kubernetes` <- `chromadb`, no OAuth server code. |
| `virtualenv` | 21.14.5 | 21.14.9 | Dev tooling only (installed by `pre-commit`), not a project dependency in `uv.lock`. |
| `chromadb` | 1.5.9 | none upstream | Not fixable; embedded `PersistentClient` only, no HTTP server. |
| `minimatch` (npm, dev, transitive) | 10.2.6 | >= 11.0.1 | **New this week** (GHSA-g3hv-75wg-m249, moderate, DoS via glob amplification). `eslint`, `@eslint/config-array` and `@typescript-eslint/typescript-estree` all still depend on `^10`, so it cannot be fixed without an `overrides` to a major. `npm audit fix --force` would *downgrade* eslint to 9 and was rejected. Dev/lint tooling only; globs come from the repo's own config. Re-check weekly. |

### Dependency updates
**Python** (`uv.lock` only, `pyproject.toml` unchanged, one batched `uv lock --upgrade-package ...`): `langchain` 1.4.7->1.4.9, `langchain-core` 1.7.1->1.7.5, `langchain-openai` 1.7.3->1.7.4, `langgraph` 1.2.18->1.2.19, `langgraph-sdk` 0.4.10->0.4.12, `langsmith` 0.14.14->0.14.17 (the langchain set moved together), `google-genai` 2.33.0->2.34.0, `google-auth` 2.62.1, `pydantic` 2.14.2 + `pydantic-core` 2.50.2 (together), `sqlalchemy` 2.1.8, `transformers` 5.22.1, `pandas` 3.1.1, `opentelemetry-*` 1.45.2 / 0.66b2 (together), `anyio`, `grpcio`, `hf-xet`, `python-multipart`, `typer`-adjacent tooling (`mypy` 2.4.1, `coverage`, `pytest-asyncio`, `types-requests`) and smaller transitive packages. Verified: `pytest` **609 passed**, `ruff`, `black --check`, `isort --check`, `mypy` clean.

**Frontend** (`package.json` floors raised to the lockfile, no range widened): `vitest` + `@vitest/coverage-v8` 5.0.5->5.1.0 (together), `@vitejs/plugin-react` 6.1.2->6.2.1, `globals` 17.13.0->17.14.0. Verified: `npm ci`, `test` (78 passed), `lint`, `build` clean. `eslint` left to Dependabot #202. `@playwright/test` stays pinned (visual snapshots).

### Major versions - flagged, NOT applied
`docling` family (-> 2.147 incl. `docling-ibm-models` 3->4, `langchain-docling` 2->3; the one change that would clear the Pillow/docling advisories - **owner decision: try it with a real ingestion run**), `pillow` 13, `filelock` 4, `oauthlib` 4, `openai` 3, `kubernetes` 37, `isort` 9, `multidict` 7, `websockets` 17, `python-dateutil` 4, `soupsieve` 4, `xxhash` 4, `typescript` 6->7 (typescript-eslint has no TS 7 support yet).

---

## 2026-10-14

> **Open PRs (verified via `list_pull_requests`):** Dependabot #171-#175 (vitest, `@vitest/coverage-v8`, vite, `@vitejs/plugin-react`, `@playwright/test` bumps in `/frontend`), #166 (release 0.6.0), #155 (docs). The frontend npm bumps are already proposed there and were **not duplicated**.

### Checks performed
- `git fetch origin`; branch `claude/modest-faraday-41bv43` reset to `origin/staging` (`2608ea8`).
- Baseline **before changes**: `uv sync --all-extras`; `uv run pytest tests/ -n auto` -> **499 passed**. Frontend `npm ci`: `npm audit` -> **0 vulnerabilities**. **Nothing broken on `staging`.**
- Security: `pip-audit` (Python 3.12) on `uv export` output; `npm -C frontend audit`.
- Outdated: `uv pip list --outdated`, `npm -C frontend outdated`.
- Playwright E2E not run in the sandbox (proxy blocks the browser CDN); CI runs it.

### Security findings (`pip-audit`, unchanged from the last cycle, none fixed)
| Package | Version | IDs | Fix | Resolution |
|---|---|---|---|---|
| `docling` | 2.120.3 | PYSEC-2026-4189..4195, CVE-2026-105748 | 2.131-2.132 | **Not applied (major).** `uv lock --upgrade-package docling ...` pulls `docling-ibm-models` 3.14.0 -> **4.0.3 (major)**. With it the 499 tests pass and `docling` imports, but the tests do not exercise real PDF conversion, so the major cannot be verified here. Not reachable: only trusted local PDF/XML are ingested. **Owner decision needed**: try it with a real ingestion run. |
| `oauthlib` | 3.3.1 | PYSEC-2026-4114 | 4.0.0 (major) | Not applied; transitive via `kubernetes` <- `chromadb`, no OAuth server code. |
| `chromadb` | 1.5.9 | PYSEC-2026-311, -3813, -3814, -3815 | none upstream | Not fixable; embedded `PersistentClient` only, no HTTP server. |

`npm audit`: 0 vulnerabilities.

### Dependency updates
`uv.lock` only, `pyproject.toml` unchanged. 40 packages moved within their current major version: `aiohttp`, `black`, `faker`, `fastapi`, `google-auth`, `google-genai`, `langchain`, `langchain-core`, `langchain-google-genai`, `langchain-openai`, `langgraph`, `langgraph-checkpoint`, `langgraph-sdk`, `langsmith`, `numpy`, `onnxruntime`, `pydantic`, `pydantic-core`, `pydantic-settings`, `pypdf`, `ruff`, `sqlalchemy`, `starlette`, `tokenizers`, `typer`, `pre-commit` and smaller transitive ones. Verified: `pytest` **499 passed**, `ruff`, `black --check`, `isort --check`, `pre-commit run --all-files` clean.

### Major versions - flagged, NOT applied
`docling-ibm-models` 3 -> 4, `langchain-docling` 2 -> 3, `openai` 2 -> 3, `huggingface-hub` 1 -> 2, `isort` 8 -> 9, `kubernetes` 36 -> 37, `oauthlib` 3 -> 4, `websockets` 15 -> 17, `multidict` 6 -> 7, `opencv-python` 4 -> 5, `semchunk` 3 -> 4, `filelock`, `packaging`, `soupsieve`, `uuid-utils`, `xxhash`. Frontend: `typescript` 6 -> 7 (typescript-eslint support not yet available), `jsdom` already ahead of the "latest" tag.

---

## 2026-10-21

> **Open PRs (verified via `mcp__github__list_pull_requests`, state=open):** #185 (feat: held-out step 5), #186-#190 (Dependabot: `@typescript-eslint/parser`, `@typescript-eslint/eslint-plugin`, `react-dom`, `eslint`, `react`). Those five packages are already proposed there and were **not duplicated** here.

### Checks performed
- `git fetch origin`; branch `claude/modest-faraday-eg3kyy` reset to `origin/staging`.
- Baseline **before changes**: `uv sync --all-extras`; `uv run pytest tests/ -n auto` -> **595 passed**; `ruff`, `black --check`, `isort --check`, `mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip` clean. Frontend: `npm ci`, `test` -> **76 passed (10 files)**, `lint`, `build` clean. **Nothing broken on `staging`.**
- Playwright E2E not run in the sandbox (proxy blocks `cdn.playwright.dev`); CI runs it with full network access.
- Security: `pip-audit --path .venv/lib/python*/site-packages` (the `requirements.txt` export route fails here because `networkx==3.7` needs a newer Python than the audit venv); `npm -C frontend audit`.
- Outdated: `uv pip list --outdated`, `npm -C frontend outdated`.

### Security findings

**`npm -C frontend audit`** -- **0 vulnerabilities** before and after.

**`pip-audit`** -- 32 findings in 6 packages, **unchanged before and after** (none fixable without a major or at all):

| Package | Version | Fix | Resolution |
|---|---|---|---|
| `pillow` | 12.3.0 | 13.0.0 (**major**), 8 CVEs (CVE-2026-112395/-397/-400/-404/-895/-896/-897/-899) | **Not applied**, see major changes. Pillow only decodes locally supplied PDFs/page images during ingestion, not user uploads |
| `docling`, `docling-slim` | 2.120.3 | 2.131.0 / 2.132.0 (15 PYSEC-2026-4190..4216 advisories) | **Not applied**: every docling >= 2.131 requires `docling-ibm-models` 4 (major). Ingestion only reads trusted local PDFs/XML |
| `oauthlib` | 3.3.1 | 4.0.0 (major), PYSEC-2026-4114 | Not applied; transitive via `kubernetes` <- `chromadb`; no OAuth server code in this app |
| `chromadb` | 1.5.9 | none upstream (5 PYSEC advisories, HTTP server) | Not fixable; not reachable (embedded `PersistentClient` only) |
| `virtualenv` | 21.14.5 | 21.14.7 (CVE-2026-113725) | Dev/tooling only, not in `uv.lock` as a project dependency; installed by `pre-commit`. Not pinned |
| `certifi` | 2026.7.22 | -- | Already at 2026.10.23 on `staging` (#193, eMudhra CAs distrusted), newer than the 2026.10.19 this update proposed |

### Dependency updates

**Python** (one batched `uv lock --upgrade-package ...`, `pyproject.toml` unchanged): `fastapi` 0.143.1->0.158.1, `starlette` 1.8.0->1.9.0, `langchain-core` 1.6.10->1.6.12, `langgraph` 1.2.15->1.2.16, `langgraph-prebuilt` 1.1.0->1.1.1, `langgraph-sdk` 0.4.7->0.4.8, `langchain-protocol` 0.0.19->0.0.20, `langsmith` 0.14.8->0.14.11, `google-genai` 2.30.1->2.32.0, `transformers` 5.19.0->5.20.2, `sqlalchemy` 2.1.4->2.1.6, `pypdf` 6.20.1->6.21.2, `pydantic-settings` 2.16.0->2.16.1, `polyfactory` 3.3.0->3.5.0 (dev), `ruff` 0.17.0->0.17.1 (dev), `pluggy` 1.6.0->1.7.0, `ormsgpack` 1.12.2->1.13.0, `jsonpatch` 1.35->1.36, `jsonpointer` 3.2.1->3.4, `platformdirs`, `distlib`, `python-discovery`, `setuptools` 84.2.1, `ast-serialize` 0.13.1. Compatibility: the langchain/langgraph/langsmith set was moved together; `fastapi` and `starlette` were moved together (fastapi's starlette range allows 1.9.0). The full test suite exercises the API, graph and chains.

**Frontend** (floors in `package.json` raised to match the lockfile, no range widened): `vite` 8.3.4->8.3.5, `vitest` and `@vitest/coverage-v8` 5.0.4->5.0.5 (moved together), `jsdom` 30.1.2->30.1.3, `@testing-library/user-event` 14.6.8, `@axe-core/playwright` 4.14.0. (`npm update` hit the known npm arborist bug `Cannot read properties of null (reading 'edgesOut')`; applied with `npm install --package-lock-only --save <pkg>@<ver>`.) `react`, `react-dom`, `eslint`, `@typescript-eslint/*` left to Dependabot #186-#190. `@playwright/test` is pinned to 1.64.0 on purpose (visual snapshots / Docker image) and was not touched.

### Major changes -- flagged for your decision, NOT applied

| Package | Current | Available | Why held back |
|---|---|---|---|
| `pillow` (transitive) | 12.3.0 | 13.0.0 | Fixes 8 CVEs. `uv lock --upgrade-package pillow` does not move it (resolver keeps 12.3.0, i.e. a dependency in the docling/torch stack still constrains it; not investigated further). Highest-value item to look at next |
| `docling` / `docling-slim` / `docling-core` / `docling-parse` | 2.120.3 | 2.141.0 | Security fixes (see above) need `docling-ibm-models` 4.0.4 (major); needs an ingestion regression run on real PDFs |
| `docling-ibm-models` (transitive) | 3.14.0 | 4.0.4 | See above |
| `langchain-docling` (direct) | 2.0.0 | 3.0.0 | Major; review together with the docling upgrade |
| `oauthlib` (transitive) | 3.3.1 | 4.0.0 | Major; advisory not reachable |
| `openai` (transitive) | 2.53.0 | 3.36.0 | `langchain-openai` still pins 2.x |
| `huggingface-hub` | 1.32.0 | 2.2.0 | Major |
| `multidict`, `filelock`, `kubernetes`, `semchunk`, `websockets`, `xxhash`, `uuid-utils`, `packaging`, `soupsieve`, `isort` (dev, 9.0.2) | -- | -- | Majors, no CVE driving them |
| `torch` / `torchvision` | 2.13.0 / 0.28.0 | 2.14.1 / 0.29.1 | Minor but a heavy ML stack that docling pins loosely; held to be done with the docling upgrade |
| `typescript` | 6.0.3 | 7.0.2 | Major (native compiler rewrite) |
| `jsdom` | 30.1.3 | "29.1.1" shown as latest | npm dist-tag oddity, ignore |

### Post-change verification
- `uv run pytest tests/ -n auto` -> **595 passed**
- `ruff check .`, `black --check .`, `isort --check .`, `mypy ...`, `pre-commit run --all-files` -> clean
- `npm -C frontend ci`, `test` -> **76 passed (10 files)**, `lint`, `build`, `audit` (0 vulnerabilities) -> clean

---

## 2026-10-28

> **Open PRs (verified via `mcp__github__list_pull_requests`, state=open):** none at the start of the run, so nothing was duplicated.

### Checks performed
- Branch `claude/modest-faraday-qwp3j5` reset to `origin/staging` (`a337661`).
- Baseline **before changes**: `uv sync --all-extras`; `uv run pytest tests/ -n auto` -> **609 passed**. Frontend `npm ci`. **Nothing broken on `staging`.** `npm audit` however reported **1 high** (see below).
- Playwright E2E not run in the sandbox; CI runs it.
- Security: `pip-audit --path .venv/lib/python*/site-packages`; `npm -C frontend audit`.
- Outdated: `uv lock --upgrade` (dry comparison against the current lock), `npm -C frontend outdated`.

### Security findings

**`npm -C frontend audit`** -- 1 high before, **0 after**: `zod` 4.4.3 -> 4.6.7 (GHSA-mrhx-c7xc-m3w5, memory exhaustion on oversized collections). It is a transitive dev dependency (`eslint-plugin-react-hooks` -> `zod`), so it was never shipped; fixed with `npm audit fix` (lockfile only).

**`pip-audit`** -- unchanged, none fixable without a major (or at all):

| Package | Version | Fix | Resolution |
|---|---|---|---|
| `pillow` | 12.3.0 | 13.0.0 (**major**), ~30 CVE/PYSEC ids | Not applied. Pillow is not imported by this repo; only docling/torchvision use it to decode locally supplied PDFs/page images. |
| `docling`, `docling-slim` | 2.120.3 | 2.131+ | Not applied: needs `docling-ibm-models` 3 -> 4 (major) that no test exercises. Ingestion reads only trusted local PDFs/XML. |
| `oauthlib` | 3.3.1 | 4.0.0 (major) | Not applied; transitive via `kubernetes` <- `chromadb`. |
| `filelock` | 3.32.3 | 4.2.1 (major) | Not applied; transitive. |
| `chromadb` | 1.5.9 | none upstream | Not reachable (embedded `PersistentClient` only). |
| `virtualenv` | 21.14.5 | 21.14.7 / 21.14.9 | Dev tooling only (installed by `pre-commit`), not a project dependency. |

### Dependency updates
`uv.lock` (61 packages, all within their current major; `pyproject.toml` unchanged), including `fastapi` -> 0.162.0, `starlette` 1.10.0, `langchain` 1.4.7, `langchain-core` 1.7.1, `langgraph` 1.2.18, `langsmith` 0.14.14, `google-genai` 2.33.0, `huggingface-hub` 1.33.0, `transformers` 5.21.0, `torch` 2.15.0, `torchvision` 0.29.2, `onnxruntime` 1.31.1, `pandas` 3.1.0, `pypdf` 6.21.4, `pydantic-settings` 2.16.2, `pytest` 9.2.0, `ruff` 0.17.3, plus the CUDA wheels torch pulls in. New transitive: `nvidia-cuda-cccl`; dropped: `nvidia-curand`.
Frontend: `@typescript-eslint/eslint-plugin` and `parser` 8.72.0 -> 8.72.1 (moved together), `zod` as above.

**Compatibility.** `typer` 0.26 -> 0.27.3 was deliberately held back: that one upgrade makes the resolver jump `docling-ibm-models` to 4.0.4 (major), so it was excluded to keep docling on the 3.x line. Found by locking each candidate on its own.

Verified: `pytest` **609 passed**, `ruff`, `black --check`, `isort --check`, `mypy` clean; frontend `test` **78 passed**, `lint`, `build` clean.

### Major versions -- flagged for your decision, NOT applied
| Package | Current | Available | Note |
|---|---|---|---|
| `docling-ibm-models` (via `docling` >= 2.131, `typer` 0.27) | 3.14.0 | 4.0.4 | Needed to clear the docling advisories; try with a real ingestion run |
| `langchain-docling` | 2.0.0 | 3.0.0 | Goes with the docling update |
| `pillow` | 12.3.0 | 13.0.0 | Clears ~30 advisories; needs an ingestion run to verify |
| `openai` | 2.53.0 | 3.40.0 | Needs a real API call to verify |
| `websockets` | 15.0.1 | 17.3 | Transitive |
| `kubernetes` / `oauthlib` / `filelock` / `multidict` / `xxhash` / `soupsieve` / `python-dateutil` | -- | 37 / 4 / 4 / 7 / 4 / 3 / 3 | Transitive |
| `isort` | 8.0.1 | 9.0.2 | Dev tool |
| `typescript` | 6.0.3 | 7.0.2 | `typescript-eslint` does not support 7 yet |
| `jsdom` | 30.1.3 | -- | `npm outdated` "latest" tag (29.1.1) is behind; ignore |

---

## 2026-10-07

> **Open PRs (verified via `mcp__github__list_pull_requests`, state=open):** #155 (docs: privacy-mode plan), #127 (vitest 5 combined), #124 / #123 (Dependabot `@vitest/coverage-v8` / `vitest` 5.x). The vitest 5 bump is already proposed there and was **not duplicated**.

### Checks performed
- `git fetch origin`; branch `claude/modest-faraday-ouyr43` reset to `origin/staging` with `git checkout -B`.
- Baseline **before changes**: `uv sync --all-extras`; `uv run pytest tests/ -n auto` -> **469 passed**; `ruff`, `black --check`, `isort --check`, `mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip`, `pre-commit run --all-files` all clean. Frontend: `npm ci`, `test` -> **70 passed (9 files)**, `lint` and `build` clean. **Nothing broken on `staging`** apart from the npm audit finding below.
- Playwright E2E not run in the sandbox (proxy blocks `cdn.playwright.dev`); CI runs it with full network access.
- Security: `pip-audit` on `uv export --format requirements-txt --no-hashes`; `npm -C frontend audit`.
- Outdated: `uv pip list --outdated`, `npm -C frontend outdated`.
- `uv lock --upgrade-package docling ...` (docling, docling-core, docling-parse, docling-slim, also pinned to `==2.131.0` / `==2.133.0`) always cascades `docling-ibm-models` 3.14.0 -> **4.0.3 (major)**, so the docling CVE fix cannot be taken as a minor bump. Reverted.

### Security findings

**`npm -C frontend audit`** -- baseline **2 high** (transitive, dev tooling): `brace-expansion` 5.0.9 (GHSA-q2hr-2g5m-vwhr, GHSA-qhr7-859c-m2p7, GHSA-6j4f-fj2g-mc7p; ReDoS/recursion DoS) and `source-map-js` 1.2.1 (GHSA-68fv-2mgg-jv7q; DoS). **Fixed** with `npm audit fix` (-> 5.0.12 and 1.2.2, lockfile only). After: **0 vulnerabilities**.

**`pip-audit`** -- **7 known vulnerabilities in 3 packages**, unchanged before and after (none fixable without a major):

| Package | Version | ID | Fix | Resolution |
|---|---|---|---|---|
| `docling` | 2.120.3 | CVE-2026-105747 -- METS-GBS tar archive: `getmembers()` builds the full member list before `max_member_count` is checked (memory DoS) | 2.131.0 | **Not applied**: needs `docling-ibm-models` 4 (major) transitively. Not reachable: only trusted local PDFs/XML are ingested, no METS-GBS tar input |
| `oauthlib` | 3.3.1 | PYSEC-2026-4114 -- non-constant-time PKCE `plain` comparison | 4.0.0 (major) | Not applied; transitive via `kubernetes` <- `chromadb`, no OAuth server code in this app |
| `chromadb` | 1.5.9 | PYSEC-2026-311, -3813, -3814, -3815 (HTTP server) | none upstream | Not fixable; not reachable (embedded `PersistentClient` only) |

### Dependency updates

**Python** (one batched `uv lock --upgrade-package ...`, each package named; no `pyproject.toml` changes):
`aiohttp` 3.14.3->3.14.4, `black` 26.5.1->26.10.0 (dev), `charset-normalizer` 3.5.2, `cryptography` 50.0.1->50.0.2, `faker` 40.41.0 (dev), `fastapi` 0.141.1->0.142.2, `google-auth` 2.58.0->2.60.0, `google-genai` 2.25.0->2.28.0, `googleapis-common-protos` 1.75.5, `langchain` 1.4.3, `langchain-core` 1.6.7, `langchain-openai` 1.6.7, `langchain-text-splitters` 1.1.3, `langgraph` 1.2.14, `langgraph-sdk` 0.4.6, `langsmith` 0.14.4, `mypy` 2.3.1->2.4.0 (dev), `ruff` 0.16.10 (dev), `transformers` 5.17.0->5.19.0, `uvicorn` 0.54.0, `orjson` 3.13.0, `opentelemetry-*` 1.44->1.45 (new transitive `opentelemetry-exporter-otlp-common`), `shapely` 2.2.0, `pypdfium2` 5.14.0, `platformdirs`, `regex`, `rpds-py`, `hf-xet`, `ollama`, `python-dotenv`, `typer`, `uvloop`, `virtualenv`, `types-requests` and other small patch/minor transitives. Held back: `torch`/`torchvision`/`triton`/`nvidia-*` (torch 2.13->2.14 left for a deliberate CUDA compatibility check), `docling` family (see above), `pydantic-core` 2.49.0 (pinned by `pydantic`), `sqlalchemy` 2.1 (minor but breaking-prone; held).

**Frontend** (lockfile only, `package.json` unchanged): `brace-expansion`, `source-map-js` (security), `vite` 8.3.1->8.3.3, `@vitejs/plugin-react` 6.1.1->6.1.2, `@typescript-eslint/*` 8.71.1, `eslint` 10.12.0, `globals` 17.13.0, `jsdom` 30.1.2. (`npm update vite` hit an npm arborist bug, `Cannot read properties of null (reading 'edgesOut')`; applied with `npm install --no-save vite@8.3.3 @vitejs/plugin-react@6.1.2` instead.)

### Major upgrades -- flagged, NOT applied

| Package | Current | Available | Why held back |
|---|---|---|---|
| `docling-ibm-models` (transitive via `docling`) | 3.14.0 | 4.0.3 | Required by every docling >= 2.131.0, i.e. the only way to fix CVE-2026-105747; needs an ingestion regression run on real PDFs |
| `oauthlib` (transitive) | 3.3.1 | 4.0.0 | Major; PYSEC-2026-4114 not reachable |
| `langchain-docling` (direct) | 2.0.0 | 3.0.0 | Major; needs compatibility review with docling |
| `openai` (transitive) | 2.53.0 | 3.26.0 | `langchain-openai` still pins 2.x |
| `huggingface-hub` | 1.32.0 | 2.1.1 | Major |
| `multidict` | 6.9.1 | 7.0.0 | Major |
| `sqlalchemy` | 2.0.54 | 2.1.4 | Held; breaking-change risk |
| `opencv-python` | 4.13.0.92 | 5.0.0.93 | Major; docling OCR path |
| `semchunk` | 3.2.5 | 4.1.1 | Major |
| `websockets` | 15.0.1 | 17.2 | Major |
| `xxhash`, `filelock`, `uuid-utils`, `packaging`, `kubernetes`, `antlr4-python3-runtime`, `isort` (dev, 9.0.2) | -- | -- | Majors / large jumps, no CVE driving them |
| `vitest`, `@vitest/coverage-v8` | 4.1.11 | 5.0.3 | Already covered by open PRs #123/#124/#127 |
| `typescript` | 6.0.3 | 7.0.2 | Major (native compiler rewrite) |
| `jsdom` | 30.1.2 | "29.1.1" shown as latest | npm dist-tag oddity, ignore |

### Post-change verification
- `uv run pytest tests/ -n auto` -> **469 passed**
- `ruff check .`, `black --check .`, `isort --check .`, `mypy ...`, `pre-commit run --all-files` -> clean
- `npm -C frontend ci`, `test` -> **70 passed (9 files)**, `lint`, `build` -> clean
- `npm -C frontend audit` -> **0 vulnerabilities** (was 2 high)
- `pip-audit` -> same 7 findings in 3 packages, all unreachable and without a minor-level fix
- Changed files: `uv.lock`, `frontend/package-lock.json`, `docs/maintenance.md` only; no env vars added.

---

## 2026-09-23

> **⚠️ Manual-maintenance-PR backlog — verified fresh via `mcp__github__list_pull_requests` (state=open), not assumed from any prior note.** **11 PRs** are currently open against `staging`. Two are this project's own prior weekly-maintenance cycles, both still `mergeable_state: clean` with no CI status reported yet (`get_status` → 0 statuses on both heads — checks appear not to have run/completed on these PRs' commits):
> - **#107** — "chore: weekly maintenance 2026-09-16 - security fixes + dependency updates" (branch `claude/modest-faraday-5i21zt`) — proposes `accelerate` 1.14.0→1.15.0 and `transformers` 5.8.1→5.17.0 (fixes PYSEC-2026-3804 / PYSEC-2026-3929) plus a batch of routine patch/minor bumps.
> - **#105** — "security: bump cryptography 49.0.0 → 50.0.1 (major version) — weekly maintenance 2026-09-09" (branch `claude/modest-faraday-9vpoxd`) — proposes the `cryptography` major bump that fixes PYSEC-2026-3552.
>
> Also open against `staging`: **#101** (docs), **#100** (weekly maintenance 2026-09-02), **#99/#98/#97/#96/#92** (5 Dependabot npm bumps), **#95** (weekly maintenance 2026-08-26), **#94** (GDPR/EU AI Act fixes). This is a **7-cycle-deep backlog of unmerged manual maintenance PRs** (#95, #100, #105, #107, plus this one) — recommend the owner **merge or close #107 and #105** (and the older #100/#95) to avoid a growing manual-PR backlog and repeated re-auditing of the same findings each week, mirroring the Job-Tracker recommendation pattern for #140/#124. None of these PRs were merged, closed, or edited by this cycle — reporting only, per instructions.
>
> Because #107 and #105 already propose the `accelerate`/`transformers` and `cryptography` fixes respectively, **this cycle deliberately does not duplicate them** — see Security findings below.

### Checks performed
- `git fetch origin`; the seed branch `claude/modest-faraday-56037b` carried no commits beyond `origin/staging`'s tip, so it was reset with `git checkout -B claude/modest-faraday-56037b origin/staging` (tip `8f11363`) per this cycle's setup instructions.
- Verified the open-PR backlog live via `mcp__github__list_pull_requests` (state=open, base=staging) — **11 open**, see banner above. Checked `pull_request_read` (`get_status`, `get`) for #107 and #105 specifically: both `mergeable_state: clean`, no commit statuses reported on either head yet.
- Baseline **before any changes**: `uv sync --all-extras` clean; `uv run pytest tests/ -n auto -v` → **177 passed**; `uv run ruff check .`, `uv run black --check .`, `uv run isort --check .`, `uv run mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip`, `uv run pre-commit run --all-files` → all clean. **Zero pre-existing failures** — nothing on `staging` was already broken.
- Baseline: `npm -C frontend ci && npm -C frontend run test` → **29 passed (5 files)**; `npm -C frontend run lint` and `npm -C frontend run build` → clean; `npm -C frontend audit` → 0 vulnerabilities.
- Playwright E2E (`npx playwright install --with-deps chromium && npm run test:e2e`, as run in CI) could **not** be executed in this sandbox — outbound proxy blocks `cdn.playwright.dev` (`403 request blocked: no rule or allowlist entry allows host`). Same sandbox network restriction noted in every prior cycle, not a code regression; CI runs it with full network access.
- Security audit: `uv export --format requirements-txt --no-hashes` + `uv run --with pip-audit pip-audit -r <export> --format columns --desc` (project's own Python 3.12 interpreter); `npm -C frontend audit`.
- Python dependency audit: `uv pip list --outdated` cross-checked with `uv tree --invert` for each candidate package, to separate direct-floor bumps from transitively-pinned ones.
- Frontend dependency audit: `npm -C frontend outdated`, cross-referenced against the 5 open Dependabot PRs (#92 `vite`, #96 `eslint-plugin-react-refresh`, #97 `@types/react-dom`, #98 `eslint`, #99 `@vitejs/plugin-react`) to avoid duplicate bumps.
- **New discovery this cycle**: attempted `uv lock --upgrade-package docling ...` (docling/docling-core/docling-parse/docling-slim together, the usual batch) and found it now cascades `docling-ibm-models` 3.14.0 → **4.0.3 (major)**, which in turn also drags `transformers` to 5.17.0 as a side effect. Reverted (`git checkout -- uv.lock`) and re-ran the batch **without** the docling family — confirmed via `uv lock --upgrade-package transformers` alone (no docling touched) that `transformers` **cannot** move past 5.8.1 on its own either — something in the current `docling-ibm-models` 3.14.0 constraint set holds it there regardless of platform. This means the `transformers` CVE fix (PYSEC-2026-3929, needs ≥5.10.0) is **only reachable together with the `docling-ibm-models` v4 major**, not as an independent minor bump — a more specific finding than prior cycles' "large jump tied to docling/torch compatibility" note. Added to Major upgrades below.
- Re-verified the `chromadb` `PYSEC-2026-311`/`-3813`/`-3814`/`-3815` findings against current `ingestion.py`/`graph/`: grepped for `Chroma`/`HttpClient`/`PersistentClient`/`trust_remote_code` — still only `chromadb.PersistentClient` / `langchain_chroma.Chroma` embedded usage, no HTTP server, `trust_remote_code` never set. `chromadb` 1.5.9 is still the latest release on PyPI (not in the outdated list) — still not reachable, still not fixable upstream.
- Confirmed `langchain-openai` 1.5.2→1.6.5 did **not** pull `openai` past 2.53.0 (checked `uv.lock` for `name = "openai"` before/after — unchanged).

### Fixes applied
No pre-existing failures found — baseline was fully green (177 pytest, all lint/format/type checks clean, frontend 29 tests/lint/build clean, 0 npm vulnerabilities). No code fixes needed. Applied a batch of routine patch/minor dependency bumps only; **no security vulnerabilities were fixed directly this cycle** because every actionable one is already proposed by an open PR (see below) or has no upstream fix yet.

### Security findings

**`pip-audit`** — **9 known vulnerabilities in 4 packages**, unchanged before → after this cycle's changes (all either already tracked by an open PR or not fixable upstream):

| Package | Version | ID | Fix available | Resolution |
|---|---|---|---|---|
| `accelerate` | 1.14.0 | PYSEC-2026-3804 — path traversal in `load_checkpoint_in_model`/`load_checkpoint_and_dispatch` via unsanitized `weight_map` entries | 1.15.0 | **Already tracked by open PR #107** — not duplicated |
| `transformers` | 5.8.1 | PYSEC-2026-3929 — arbitrary file write via path traversal in `save_pretrained()`'s `chat_template` key handling | 5.10.0 (but see note above: only reachable bundled with `docling-ibm-models` v4) | **Already tracked by open PR #107** — not duplicated; also newly found to require the `docling-ibm-models` major (see Major upgrades) |
| `chromadb` | 1.5.9 | PYSEC-2026-311, PYSEC-2026-3813, PYSEC-2026-3814, PYSEC-2026-3815 — pre-auth code injection, cross-tenant RBAC gaps (all target the HTTP server) | None — 1.5.9 is still latest on PyPI | **Not fixable** — no patched release exists; **not reachable** (embedded `PersistentClient` only, no HTTP server, `trust_remote_code` never set) |
| `cryptography` | 49.0.0 | PYSEC-2026-3552 — Bleichenbacher-style oracle in `pkcs7_decrypt_der`/`_pem`/`_smime` | 50.0.1 (major) | **Already tracked by open PR #105** — not duplicated; not reachable (transitive-only via `google-auth`, no PKCS#7/S-MIME usage) |

**`npm -C frontend audit`** — **0 vulnerabilities**, both before and after changes.

### Dependency updates

**Python backend** — applied via one batched `uv lock --upgrade-package <name> ...` call (each package named explicitly, never a blanket `uv lock --upgrade`), all within `pyproject.toml`'s existing `>=` floors — **no `pyproject.toml` edits needed**. The `docling`/`docling-core`/`docling-parse`/`docling-slim` family and `transformers`/`accelerate` were deliberately excluded (see Checks performed — cascades into a major, and/or already tracked by #107):

| Package | Before | After | Type | Notes |
|---|---|---|---|---|
| `langchain` | 1.3.15 | 1.4.2 | minor | |
| `langchain-core` | 1.6.0 | 1.6.4 | patch | |
| `langchain-openai` | 1.5.2 | 1.6.5 | minor | confirmed `openai` stayed pinned at 2.53.0 |
| `langchain-google-genai` | 4.3.4 | 4.4.0 | minor | |
| `langchain-protocol` | 0.0.18 | 0.0.19 | patch | |
| `langgraph` | 1.2.11 | 1.2.12 | patch | |
| `langgraph-sdk` | 0.4.3 | 0.4.5 | patch | |
| `langsmith` | 0.11.1 | 0.14.0 | minor | |
| `google-auth` | 2.56.3 | 2.58.0 | minor | |
| `google-genai` | 2.18.1 | 2.25.0 | minor | |
| `googleapis-common-protos` | 1.75.1 | 1.75.3 | patch | |
| `grpcio` | 1.83.0 | 1.84.0 | minor | |
| `huggingface-hub` | 1.28.0 | 1.32.0 | minor | |
| `pypdf` | 6.16.1 | 6.19.0 | minor | |
| `pydantic` | 2.13.4 | 2.13.5 | patch | |
| `pydantic-core` | 2.46.4 | 2.46.5 | patch | |
| `sqlalchemy` | 2.0.52 | 2.0.54 | patch | |
| `starlette` | 1.6.0 | 1.7.0 | minor | transitive via `fastapi`, within its allowed range |
| `uvicorn` | 0.52.4 | 0.53.0 | minor | |
| `anyio` | 4.14.2 | 4.15.1 | minor | |
| `numpy` | 2.5.2 | 2.5.3 | patch | |
| `pandas` | 3.0.5 | 3.0.6 | patch | |
| `scipy` | 1.18.0 | 1.18.1 | patch | |
| `onnxruntime` | 1.29.0 | 1.30.0 | minor | |
| `lxml` | 6.1.2 | 6.1.3 | patch | |
| `fsspec` | 2026.7.0 | 2026.9.0 | minor (calver) | |
| `regex` | 2026.7.19 | 2026.9.10 | minor (calver) | |
| `multidict` | 6.7.1 | 6.9.1 | minor | |
| `yarl` | 1.24.5 | 1.25.1 | minor | |
| `urllib3` | 2.7.0 | 2.8.0 | minor | |
| `idna` | 3.19 | 3.20 | minor | |
| `jiter` | 0.16.0 | 0.17.0 | minor | |
| `mmh3` | 5.2.1 | 5.3.0 | minor | |
| `networkx` | 3.6.1 | 3.7 | minor | |
| `protobuf` | 7.35.1 | 7.36.2 | minor | |
| `propcache` | 0.5.2 | 0.5.4 | patch | |
| `greenlet` | 3.5.5 | 3.5.6 | patch | |
| `platformdirs` | 4.11.3 | 4.11.12 | patch | |
| `watchfiles` | 1.2.0 | 1.3.0 | minor | |
| `websocket-client` | 1.9.0 | 1.9.2 | patch | |
| `tqdm` | 4.70.0 | 4.70.1 | patch | |
| `mail-parser` | 4.6.2 | 4.6.5 | patch | |
| `latex2mathml` | 3.81.0 | 3.81.1 | patch | |
| `python-discovery` | 1.5.2 | 1.6.1 | minor | |
| `types-requests` (dev) | 2.33.0.20260712 | 2.33.0.20260906 | patch | |
| `ruff` (dev) | 0.16.3 | 0.16.8 | patch | |
| `build` (dev) | 1.5.0 | 1.6.1 | minor | |
| `click` | 8.4.2 | 8.5.0 | minor | |
| `durationpy` | 0.10 | 0.11 | patch | |
| `faker` (dev) | 40.36.0 | 40.39.0 | minor | |
| `pyproject-hooks` (dev) | 1.2.0 | 1.3.3 | minor | |
| `virtualenv` (dev) | 21.7.4 | 21.11.1 | minor | |
| new transitive: `httpcore2`, `httpx2`, `httpx2-jsfetch`, `truststore` | — | — | — | pulled in by the `starlette`/`langchain` bumps above; reviewed, no code depends on them directly |

**Frontend** — applied via `npm update <pkg> ...` naming only packages **not** already covered by an open Dependabot PR (package.json semver ranges unchanged, `package-lock.json` refreshed only):

| Package | Before | After | Type |
|---|---|---|---|
| `react` | 19.2.8 | 19.3.0 | minor |
| `react-dom` | 19.2.8 | 19.3.0 | minor |
| `@types/react` | 19.2.18 | 19.3.0 | minor |
| `@typescript-eslint/eslint-plugin` | 8.67.0 | 8.70.1 | minor |
| `@typescript-eslint/parser` | 8.67.0 | 8.70.1 | minor |
| `@testing-library/react` | 16.3.2 | 16.3.3 | patch |
| `@testing-library/user-event` | 14.6.5 | 14.6.7 | patch |
| `@playwright/test` | 1.62.1 | 1.63.0 | minor |
| `globals` | 17.11.0 | 17.12.0 | minor |
| `jsdom` | 30.0.1 | 30.1.1 | minor |

Explicitly **not** touched (covered by an open Dependabot PR — see banner above): `vite` (#92), `eslint-plugin-react-refresh` (#96), `@types/react-dom` (#97), `eslint` (#98), `@vitejs/plugin-react` (#99).

### Major upgrades — flagged, NOT applied

| Package | Current | Available | Why held back |
|---|---|---|---|
| `cryptography` (Python, transitive via `google-auth`) | 49.0.0 | 50.0.1 | Major; fixes PYSEC-2026-3552 but not reachable in this app — **already proposed by open PR #105**, recommend merging or closing it rather than re-flagging indefinitely |
| `docling-ibm-models` (Python, transitive via `docling`/`docling-slim`) | 3.14.0 | 4.0.3 | **New this cycle** — major; discovered that bumping `docling`/`docling-core`/`docling-parse`/`docling-slim` as a set now pulls this in, and it's also the only path to a full `transformers` CVE fix (see Checks performed). Needs a dedicated compatibility review of `docling`'s OCR/layout pipeline against `docling-ibm-models` v4 before bumping |
| `transformers` (Python, transitive via `docling`/`docling-ibm-models`) | 5.8.1 | 5.17.0 | Fixes PYSEC-2026-3929 at ≥5.10.0, but this cycle confirmed it cannot move independently of the `docling-ibm-models` major above — **partially proposed by open PR #107** (which bumps it to 5.17.0 directly as an explicit `pyproject.toml` dependency, sidestepping the docling constraint); recommend merging or closing #107 |
| `accelerate` (Python, transitive via `docling-ibm-models`) | 1.14.0 | 1.15.0 | Fixes PYSEC-2026-3804 — **already proposed by open PR #107** |
| `opencv-python` (Python, transitive via `docling`/`rapidocr`) | 4.13.0.92 | 5.0.0.93 | Major; known breaking-change risk for docling's OCR path — held back every cycle since 2026-07-08 |
| `semchunk` (Python, transitive via `docling`) | 3.2.5 | 4.1.1 | Major; carried over from 2026-07-15 |
| `websockets` (Python, transitive) | 15.0.1 | 17.1 | Major (two majors behind); carried over, gap has grown |
| `openai` (Python, transitive via `langchain-openai`) | 2.53.0 | 3.19.0 | Major SDK rewrite; confirmed `langchain-openai` 1.6.5 still pins below 3.x — gap keeps growing cycle over cycle (was 3.3.1 on 2026-08-19) |
| `langchain-docling` (Python, direct) | 2.0.0 | 3.0.0 | Major; carried over from 2026-08-19, still needs its own compatibility review against `docling` 2.x |
| `xxhash` (Python, transitive via `langgraph`/`langsmith`) | 3.8.1 | 4.0.1 | Major; no CVE driving it, carried over |
| `antlr4-python3-runtime` (Python, transitive via `omegaconf`←`rapidocr`←`docling`) | 4.9.3 | 4.13.2 | Large jump, transitive-pinned by `omegaconf`'s compatibility range |
| `filelock` (Python, transitive) | 3.32.3 | 4.0.1 | **New this cycle** — major; no CVE driving it |
| `uuid-utils` (Python, transitive) | 0.17.0 | 1.0.0 | **New this cycle** — crossing to a stable 1.0 major; no CVE driving it |
| `packaging` (Python, transitive) | 24.2 | 26.3 | **New this cycle** — 2-major jump; widely depended on transitively, needs a careful review rather than a drive-by bump |
| `isort` (dev, direct — `pyproject.toml` pin `>=8.0.1`) | 8.0.1 | 9.0.1 | **New this cycle**; major, dev-only tooling, low risk but held back pending deliberate review |
| `vitest` (frontend) | 4.1.11 | 5.0.1 | **New this cycle** — major; would need `@vitest/*` companions reviewed together |
| `typescript` (frontend) | 6.0.3 | 7.0.2 | Major (TS7 "Corsa" native compiler rewrite) — still no Dependabot PR tracking it |
| `eslint-plugin-react-refresh` (frontend) | 0.4.26 | 0.5.7 | 0.x "minor" that is breaking-change-equivalent per this project's semver-zero convention — **partially tracked by open Dependabot PR #96** (targets 0.5.5 only); a residual gap to 0.5.7 will remain even after #96 merges |

### Infrastructure pins reviewed — no drift
- `Dockerfile`: `python:3.12-slim` — matches CI's `python-version: "3.12"` and `.python-version`
- `frontend/Dockerfile`: `node:22-alpine` — matches CI's `node-version: "22"`
- `nginx:alpine` (frontend/Dockerfile stage 2) — floating tag, no pinned-stale patch to bump

### Post-change verification
All checks re-run after dependency bumps, everything green:
- `uv run pytest tests/ -n auto -v` → **177 passed**
- `uv run ruff check .` → clean
- `uv run black --check .` → clean
- `uv run isort --check .` → clean
- `uv run mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip` → clean
- `uv run pre-commit run --all-files` → clean (black, isort)
- `npm -C frontend run test` → **29 passed (5 files)**
- `npm -C frontend run lint` → clean
- `npm -C frontend run build` → clean
- `npm -C frontend audit` → 0 vulnerabilities (unchanged)
- `pip-audit` → same 9 known vulnerabilities in 4 packages as before changes (all already tracked by open PRs #105/#107, or not fixable upstream — see Security findings)
- Confirmed via `git diff --stat` that only `uv.lock` and `frontend/package-lock.json` changed — no `pyproject.toml` or `package.json` range edits were needed, and no env vars were added (`.env.example` untouched)

---

## 2026-09-16

> **Open-PR backlog — verified fresh via `mcp__github__list_pull_requests` (state=open).** **10** PRs open against `staging`: **5 Dependabot** (`#99` `@vitejs/plugin-react` 6.0.5→6.1.1, `#98` `eslint` 10.8.1→10.9.1, `#97` `@types/react-dom` 19.2.4→19.2.5, `#96` `eslint-plugin-react-refresh` 0.4.26→0.5.5, `#92` `vite` 8.2.1→8.2.2) and **5 non-Dependabot** (`#105` major `cryptography` 49.0.0→50.0.1 bump, `#101` docs, `#100` weekly maintenance 2026-09-02, `#95` weekly maintenance 2026-08-26, `#94` GDPR/EU AI Act fixes). None of these were touched, merged, or duplicated — every package Dependabot already has open against was explicitly excluded from this cycle's dependency-update pass below.

### Checks performed
- `git fetch origin`, then fast-forward merged `origin/staging` (`8f11363`) into the fresh branch `claude/modest-faraday-5i21zt` (which started at `39182e8`, the older `master`/PR-#56 point) — no unique local commits existed yet, so this was a clean fast-forward, no conflicts.
- Verified the open-PR backlog live via `mcp__github__list_pull_requests` (state=open) rather than trusting the pre-supplied context — confirmed 10 open (5 Dependabot, 5 non-Dependabot, see banner above).
- Baseline **before any changes**: `uv sync --all-extras && uv run pytest tests/ -v` → **177 passed**, zero pre-existing failures. `uv run ruff check .`, `uv run black --check .`, `uv run isort --check .`, `uv run mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip`, `uv run pre-commit run --all-files` → all clean.
- Baseline: `npm -C frontend ci && npm -C frontend run test` → **29 passed (5 files)**; `npm -C frontend run lint` and `npm -C frontend run build` → clean.
- Playwright E2E (`npx playwright install --with-deps chromium && npm run test:e2e`, as run in CI) could **not** be executed in this sandbox — the outbound proxy blocks `cdn.playwright.dev` (`403 request blocked: no rule or allowlist entry allows host`). Sandbox network restriction, not a code regression; CI itself runs this with full network access.
- Security audit: `uv export --format requirements-txt --no-hashes -o /tmp/reqs.txt` + `uv run --with pip-audit pip-audit -r /tmp/reqs.txt` (run against the project's own Python 3.12 interpreter via `uv run --with`, since the globally-installed `pip-audit` resolves against the system's default Python 3.11 and fails on this project's `>=3.12`-only pins); `npm -C frontend audit`.
- Python dependency audit: `uv pip list --outdated`, cross-referenced against `pyproject.toml`'s direct dependency list to separate direct vs. transitive candidates.
- Frontend dependency audit: `npm -C frontend outdated`, excluding every package already the target of an open Dependabot PR (see banner).
- Re-verified the chromadb `PYSEC-2026-311`/`-3813`/`-3814`/`-3815` findings against `ingestion.py`: grepped for `Chroma`/`HttpClient`/`PersistentClient`/`trust_remote_code` — still only `chromadb.PersistentClient` (embedded, on-disk) at `ingestion.py:123` and `:760`, no HTTP server component exposed, `trust_remote_code` never set. Confirmed via PyPI metadata that `1.5.9` is still the latest release — no fix exists upstream yet.
- Confirmed `docling-ibm-models`'s actual installed-metadata requirement (`importlib.metadata.requires`) allows `transformers<6.0.0,>=4.42.0` on non-Darwin platforms (only macOS is restricted to `<5.9.0`) and `accelerate<2.0.0,>=1.2.1` — so forcing newer `transformers`/`accelerate` via explicit `pyproject.toml` entries stays within `docling-ibm-models`' own compatibility range on our (Linux CI) platform; `uv lock` resolved without pulling any major-version transitive bump.

### Fixes applied
Baseline was fully green (177 pytest, all lint/format/type checks clean, frontend 29 tests/lint/build clean) — no pre-existing failures to fix. Applied two **security fixes** (`accelerate`, `transformers`, both newly surfaced by this cycle's `pip-audit` run and not covered by any open Dependabot PR) plus a batch of routine minor dependency bumps.

### Security findings

**`pip-audit`** — **9 known vulnerabilities in 4 packages** found before fixes; **7 vulnerabilities in 2 packages** remain after fixes (both carried over, no fix currently applicable):

| Package | Version | ID | Resolution |
|---|---|---|---|
| `accelerate` | 1.14.0 | PYSEC-2026-3804 (path traversal in `load_checkpoint_in_model`/`load_checkpoint_and_dispatch` via unsanitized `weight_map` entries) | **Fixed** — upgraded to 1.15.0 |
| `transformers` | 5.8.1 | PYSEC-2026-3929 | **Fixed** — upgraded to 5.17.0 (advisory's minimum fix is 5.10.0; resolver landed on the current latest, still within the same major line and `docling-ibm-models`' allowed range) |
| `chromadb` | 1.5.9 | PYSEC-2026-311, PYSEC-2026-3813, PYSEC-2026-3814, PYSEC-2026-3815 | **Not fixable** — still latest on PyPI, carried over unchanged; **not reachable** in this app (embedded `PersistentClient` only, no HTTP server, `trust_remote_code` never set — all four advisories target the HTTP server's collections/RBAC endpoints) |
| `cryptography` | 49.0.0 | PYSEC-2026-3552 | **Fix requires major bump (50.0.0)** — already in flight via open PR **#105**, not duplicated here |

**`npm -C frontend audit`** — **0 vulnerabilities**, both before and after changes.

### Dependency updates

**Python backend** — `transformers` and `accelerate` added as explicit direct dependencies in `pyproject.toml` (they were previously transitive-only via `docling-ibm-models`, with no way to force a security-fixed version without pinning them ourselves); everything else applied via one batched `uv lock --upgrade-package <name> ...` call (each package named explicitly, never a blanket `uv lock --upgrade`):

| Package | Before | After | Type | Notes |
|---|---|---|---|---|
| `accelerate` | 1.14.0 | 1.15.0 | minor | **security fix** (PYSEC-2026-3804); now a direct `pyproject.toml` dependency (`>=1.15.0`) |
| `transformers` | 5.8.1 | 5.17.0 | minor (large jump, same major) | **security fix** (PYSEC-2026-3929); now a direct `pyproject.toml` dependency (`>=5.10.0`) |
| `tokenizers` | 0.22.2 | 0.23.2 | minor | transitive, pulled in by the `transformers` bump |
| `langchain` | 1.3.15 | 1.4.1 | minor | |
| `langchain-core` | 1.6.0 | 1.6.3 | patch | transitive via `langchain` |
| `langchain-google-genai` | 4.3.4 | 4.4.0 | minor | still satisfies the `>=4` floor enforced by `tests/test_dependency_constraints.py` |
| `langchain-openai` | 1.5.2 | 1.6.2 | minor | verified `openai` stayed pinned below 3.x, did not pull the major SDK rewrite |
| `google-genai` | 2.18.1 | 2.23.0 | minor | transitive via `langchain-google-genai` |
| `pypdf` | 6.16.1 | 6.19.0 | minor | |
| `uvicorn` | 0.52.4 | 0.53.0 | minor | |
| `docling-core`, `docling-ibm-models` | 2.92.0 / 3.14.0 | now multi-resolved (2.92.0/2.97.0, 3.13.2/3.14.0 depending on platform marker) | — | side effect of the `transformers`/`accelerate` bump; not a version regression, `uv` simply added platform-specific resolution branches |

**Frontend** — applied via targeted `npm update <package> ...` naming only the packages **not** already covered by an open Dependabot PR (`package.json`'s existing `^`/`~` ranges already permitted these versions, so only `package-lock.json` changed, no `package.json` edits needed):

| Package | Before | After | Type |
|---|---|---|---|
| `react` | 19.2.8 | 19.3.0 | minor |
| `react-dom` | 19.2.8 | 19.3.0 | minor |
| `@types/react` | 19.2.18 | 19.3.0 | minor |
| `@typescript-eslint/eslint-plugin` | 8.67.0 | 8.70.0 | minor |
| `@typescript-eslint/parser` | 8.67.0 | 8.70.0 | minor |
| `@playwright/test` (dev) | 1.62.1 | 1.63.0 | minor |
| `@testing-library/react` (dev) | 16.3.2 | 16.3.3 | patch |
| `@testing-library/user-event` (dev) | 14.6.5 | 14.6.7 | patch |
| `globals` (dev) | 17.11.0 | 17.12.0 | minor |
| `scheduler` | 0.27.0 | 0.28.0 | minor | transitive via `react-dom` |

Explicitly **skipped** (already the target of an open Dependabot PR, to avoid a duplicate/conflicting bump): `eslint` (→10.9.1 via #98), `eslint-plugin-react-refresh` (→0.5.5 via #96), `@types/react-dom` (→19.2.5 via #97), `vite` (→8.2.2 via #92), `@vitejs/plugin-react` (→6.1.1 via #99).

### Major upgrades — flagged, NOT applied

| Package | Current | Available | Why held back |
|---|---|---|---|
| `cryptography` (Python, transitive via `google-auth`) | 49.0.0 | 50.0.0 | Major; fixes PYSEC-2026-3552 but not reachable in this app (no PKCS#7/S-MIME usage) — **already has an open PR (#105)**, intentionally not duplicated |
| `langchain-docling` (Python, direct) | 2.0.0 | 3.0.0 | Major; needs its own compatibility review against the `docling` 2.x line before bumping |
| `docling` (Python, direct) | 2.120.3 | 2.128.0 | Not itself major, but bumping it risks cascading `docling-ibm-models` to its new `4.0.2` major release (currently resolved at 3.13.2/3.14.0) — deferred pending a dedicated review of that cascade |
| `openai` (Python, transitive via `langchain-openai`) | 2.53.0 | 3.14.1 | Major SDK rewrite; confirmed `langchain-openai` 1.6.2 still pins below 3.x — gap has grown again this cycle |
| `opencv-python` (Python, transitive via `docling`/`rapidocr`) | 4.13.0.92 | 5.0.0.93 | Major; known breaking-change risk for docling's OCR path — held back every cycle since 2026-07-08 |
| `semchunk` (Python, transitive via `docling`) | 3.2.5 | 4.1.1 | Major; carried over from 2026-07-15 |
| `websockets` (Python, transitive) | 15.0.1 | 17.1 | Major (multiple majors behind); carried over |
| `xxhash` (Python, transitive via `langgraph`/`langsmith`) | 3.8.1 | 4.0.1 | Major; no CVE driving it, carried over |
| `antlr4-python3-runtime` (Python, transitive via `omegaconf`←`rapidocr`←`docling`) | 4.9.3 | 4.13.2 | Large jump, transitive-pinned by `omegaconf`'s compatibility range — same category as `opencv-python` |
| `isort` (Python, dev) | 8.0.1 | 9.0.1 | Major; dev-only tooling, deferred pending a dedicated formatting-diff review |
| `typescript` (frontend) | 6.0.3 | 7.0.2 | Major (TS7 "Corsa" native compiler rewrite) — no open Dependabot PR tracking it currently |
| `vitest` (frontend) | 4.1.11 | 5.0.1 | Major — no open Dependabot PR tracking it currently; would also need `@vitest/*` companion packages reviewed together |

### Post-change verification
All checks re-run after dependency bumps, everything green:
- `uv run pytest tests/ -v` → **177 passed**
- `uv run ruff check .` → clean
- `uv run black --check .` → clean
- `uv run isort --check .` → clean
- `uv run mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip` → clean
- `uv run pre-commit run --all-files` → clean (black, isort)
- `npm -C frontend run test` → **29 passed (5 files)**
- `npm -C frontend run lint` → clean
- `npm -C frontend run build` → clean
- `npm -C frontend audit` → 0 vulnerabilities
- `pip-audit` → same 2 known, non-reachable/already-tracked findings as before changes (no new vulnerabilities; 2 of the original 4 flagged packages fixed)
- `git diff --stat` confirms only `pyproject.toml` (2 new direct deps), `uv.lock`, and `frontend/package-lock.json` changed — no `frontend/package.json` range edits were needed

---

## 2026-08-19

> **Note on `docs/maintenance.md` staleness:** this file's history lives on `staging`, and `staging` currently has entries through 2026-08-12 — this cycle is not actually two months late. The "last entry 2026-06-17" observation applies only to `master`, which is **61 commits behind `staging`** (`git rev-list --left-right --count origin/master...origin/staging` → `1  61`) — confirmed by `git show origin/master:docs/maintenance.md`, whose latest entry is indeed the 2026-06-17 one. Every weekly cycle since 2026-07-08 has landed correctly on `staging` (see git log: `54f187c`, `b9dab7b`, `9250bb8`, `b001c83`, `f2cf6be`); they just haven't been promoted to `master` via a `staging`→`master` merge. Recommend the owner merge `staging` → `master` to bring the production branch's log (and code) current — a ~2-month-old `master` means production is missing 5 cycles of dependency/security fixes. Open-PR backlog verified fresh via `mcp__github__list_pull_requests` (state=open): **0 open PRs**, matching the pre-verified context for this cycle.

### Checks performed
- `git fetch origin staging master`, then `git reset --hard origin/staging` (branch `claude/modest-faraday-jdicez`, tip `4d370de`) — starting fresh per this cycle's setup, no prior local commits to reconcile.
- Verified open-PR backlog live via `mcp__github__list_pull_requests` (state=open) → 0, confirming the pre-checked context.
- Baseline **before any changes**: `uv sync --all-extras && uv run pytest tests/ -n auto -v` → **177 passed**; `uv run ruff check .`, `uv run black --check .`, `uv run isort --check .`, `uv run mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip`, `uv run pre-commit run --all-files` → all clean.
- Baseline: `npm -C frontend ci && npm -C frontend run test` → **29 passed (5 files)**; `npm -C frontend run lint` and `npm -C frontend run build` → clean.
- Playwright E2E (`npx playwright install --with-deps chromium && npm run test:e2e`, as run in CI) could **not** be executed in this sandbox — the outbound proxy blocks `cdn.playwright.dev` (`403 request blocked: no rule or allowlist entry allows host`). This is a sandbox network restriction, not a code regression; not run in any prior maintenance cycle either (same environment).
- Python dependency audit: `uv pip list --outdated` cross-checked against prior cycle's transitive-pinning notes (opencv-python/antlr4-python3-runtime still pinned via docling/rapidocr/omegaconf; nvidia-*/cuda-* packages still pinned by torch's CUDA runtime requirement — none moved).
- Frontend dependency audit: `npm -C frontend outdated`.
- Security audit: `uv export --format requirements-txt --no-hashes` + `uv run --with pip-audit pip-audit -r <export>` (project's own Python 3.12 interpreter — a bare `pip-audit -r <export>` against the live index still fails resolving point releases newer than published upstream, same issue as every prior cycle); `npm -C frontend audit`.
- Verified `langchain-openai` 1.4.3→1.5.2 does **not** pull the `openai` 3.x major transitively (checked `uv.lock` before/after in isolation — `openai` stayed pinned at `2.53.0`).

### Fixes applied
No pre-existing failures found — baseline was fully green (177 pytest, all lint/format/type checks clean, frontend 29 tests/lint/build clean). No code fixes needed. Applied a batch of routine patch/minor dependency bumps only (no new security vulnerabilities found this cycle).

### Security findings

**`pip-audit`** — **2 known vulnerabilities in 2 packages**, both carried over unchanged from 2026-08-12, no new findings:

| Package | Version | ID | Resolution |
|---|---|---|---|
| `chromadb` | 1.5.9 | PYSEC-2026-311 | **Not fixable** — still latest on PyPI; **not reachable** (embedded `PersistentClient` only, no HTTP server, `trust_remote_code` never set) |
| `cryptography` | 49.0.0 | PYSEC-2026-3552 | **Fix requires major bump (50.0.0)** — not applied, see Major upgrades below; **not reachable** (transitive-only via `google-auth`, no PKCS#7/S-MIME usage) |

**`npm -C frontend audit`** — **0 vulnerabilities**, both before and after changes.

### Dependency updates

**Python backend** — applied via one batched `uv lock --upgrade-package <name> ...` call (each package named explicitly, never a blanket `uv lock --upgrade`), all within `pyproject.toml`'s existing `>=` floors — **no `pyproject.toml` edits needed**:

| Package | Before | After | Type | Notes |
|---|---|---|---|---|
| `langchain-core` | 1.5.4 | 1.6.0 | minor | |
| `langchain-openai` | 1.4.3 | 1.5.2 | minor | verified `openai` stayed pinned at 2.53.0, did not pull the 3.x major |
| `langchain-google-genai` | 4.3.3 | 4.3.4 | patch | |
| `langgraph-sdk` | 0.4.2 | 0.4.3 | patch | |
| `langsmith` | 0.10.18 | 0.11.1 | minor | |
| `docling` | 2.119.0 | 2.120.3 | patch | confirmed `opencv-python` stayed at `4.13.0.92` — same trap avoided as every prior cycle |
| `docling-core` | 2.91.0 | 2.92.0 | patch | |
| `docling-parse` | 7.12.1 | 7.14.0 | minor | |
| `docling-slim` | 2.119.0 | 2.120.3 | patch | |
| `google-genai` | 2.17.0 | 2.18.1 | minor | |
| `huggingface-hub` | 1.27.0 | 1.28.0 | minor | |
| `onnxruntime` | 1.28.0 | 1.29.0 | minor | |
| `pypdf` | 6.15.0 | 6.16.1 | minor | |
| `pypdfium2` | 5.12.1 | 5.13.0 | minor | |
| `tiktoken` | 0.13.0 | 0.14.0 | minor | |
| `uvicorn` | 0.52.1 | 0.52.4 | patch | |
| `orjson` | 3.11.9 | 3.12.0 | minor | |
| `lxml` | 6.1.1 | 6.1.2 | patch | |
| `filelock` | 3.32.2 | 3.32.3 | patch | |
| `idna` | 3.18 | 3.19 | minor | |
| `librt` | 0.13.0 | 0.15.0 | minor | |
| `mail-parser` | 4.6.1 | 4.6.2 | patch | |
| `platformdirs` | 4.11.2 | 4.11.3 | patch | |
| `pygments` | 2.20.0 | 2.21.0 | minor | |
| `python-dotenv` | 1.2.2 | 1.2.3 | patch | |
| `charset-normalizer` | 3.5.0 | 3.5.1 | patch | |
| `ruff` (dev) | 0.16.2 | 0.16.3 | patch | |
| `mypy` (dev) | 2.3.0 | 2.3.1 | patch | |
| `typer`, `mpmath`, `packaging`, `pydantic-core`, `tokenizers` | — | — | — | requested but did not move — held at current versions by other packages' compatibility constraints elsewhere in the tree |

**Frontend** — applied via `npm -C frontend update` (package.json semver ranges unchanged, `package-lock.json` refreshed only):

| Package | Before | After | Type |
|---|---|---|---|
| `@testing-library/user-event` | 14.6.4 | 14.6.5 | patch |
| `@typescript-eslint/eslint-plugin` | 8.66.0 | 8.67.0 | patch |
| `@typescript-eslint/parser` | 8.66.0 | 8.67.0 | patch |
| `vitest` | 4.1.10 | 4.1.11 | patch |
| assorted transitive patch bumps | — | — | — |

### Major upgrades — flagged, NOT applied

| Package | Current | Available | Why held back |
|---|---|---|---|
| `cryptography` (Python, transitive via `google-auth`) | 49.0.0 | 50.0.0 | Major; fixes PYSEC-2026-3552 but not reachable in this app — carried over, still needs dedicated review |
| `opencv-python` (Python, transitive via `docling`/`rapidocr`) | 4.13.0.92 | 5.0.0.93 | Major; known breaking-change risk for docling's OCR path — held back every cycle since 2026-07-08 |
| `semchunk` (Python, transitive via `docling`) | 3.2.5 | 4.1.1 | Major; carried over from 2026-07-15 |
| `websockets` (Python, transitive) | 15.0.1 | 17.0.1 | Major (two majors behind); carried over |
| `transformers` (Python, transitive via `docling`/`torch`) | 5.8.1 | 5.15.1 | Large jump tied to `docling`/`torch` compatibility — deferred, gap has grown further this cycle |
| `openai` (Python, transitive via `langchain-openai`) | 2.53.0 | 3.3.1 | Major SDK rewrite; confirmed `langchain-openai` 1.5.2 still pins below 3.x — gap has grown since 2026-08-12 (was 3.0.0, now 3.3.1) |
| `langchain-docling` (Python) | 2.0.0 | 3.0.0 | **New this cycle** — major; not bumped, needs its own compatibility review against `docling` 2.x |
| `xxhash` (Python, transitive via `langgraph`/`langsmith`) | 3.8.1 | 4.0.1 | Major; no CVE driving it, carried over |
| `antlr4-python3-runtime` (Python, transitive via `omegaconf`←`rapidocr`←`docling`) | 4.9.3 | 4.13.2 | Large jump, transitive-pinned by `omegaconf`'s compatibility range — same category as `opencv-python` |
| `ast-serialize` (Python, transitive via `mypy`, dev-only) | 0.6.0 | 0.8.0 | 0.x "zero-ver" jump, breaking-change-equivalent per convention — dev-only, low risk, held back |
| `eslint-plugin-react-refresh` (frontend) | 0.4.26 | 0.5.4 | 0.x "minor" that is breaking-change-equivalent per semver-zero convention — no open Dependabot PR tracking it currently |
| `typescript` (frontend) | 6.0.3 | 7.0.2 | Major (TS7 "Corsa" native compiler rewrite) — no open Dependabot PR tracking it currently |

### Infrastructure pins reviewed — no drift
- `Dockerfile`: `python:3.12-slim` — matches CI's `python-version: "3.12"` and `.python-version`
- `frontend/Dockerfile`: `node:22-alpine` — matches CI's `node-version: "22"`
- `nginx:alpine` (frontend/Dockerfile stage 2) — floating tag, no pinned-stale patch to bump

### Post-change verification
All checks re-run after dependency bumps, everything green:
- `uv run pytest tests/ -n auto -v` → **177 passed**
- `uv run ruff check .` → clean
- `uv run black --check .` → clean
- `uv run isort --check .` → clean
- `uv run mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip` → clean
- `uv run pre-commit run --all-files` → clean (black, isort)
- `npm -C frontend run test` → **29 passed (5 files)**
- `npm -C frontend run lint` → clean
- `npm -C frontend run build` → clean
- `npm -C frontend audit` → 0 vulnerabilities
- `pip-audit` → same 2 known, non-reachable findings as before changes (no new vulnerabilities)
- Confirmed via `git diff --stat` that only `uv.lock` and `frontend/package-lock.json` changed — no `pyproject.toml` or `package.json` range edits were needed

---

## 2026-08-12

> **Open-PR backlog — verified fresh via `mcp__github__list_pull_requests` (state=open).** Only **2** PRs open against `staging`, both Dependabot: **#80** (`globals` 17.7.0→17.9.0) and **#79** (`vite` 8.2.0→8.2.1). This is a markedly healthier state than the 2026-07-22/2026-08-05 cycles, which each flagged a growing backlog of unmerged prior maintenance PRs (#56–#60, #74, #71, #75) — that backlog appears to have been cleared since the last cycle. Both open packages were explicitly excluded from this cycle's dependency-update pass to avoid duplicate/conflicting bumps.

### Checks performed
- `git fetch origin`, then diffed the local branch (`claude/modest-faraday-l94b2x`) both directions against `origin/staging`. The only "unique" local commit (`39182e8`, a merge-PR-#56-into-master wrapper) had **zero diff** vs. the merge-base — confirmed via `git diff <merge-base> 39182e8 --stat` (empty) — so it carried no real content. Reset the branch to `origin/staging`'s actual tip (`8082b30`) rather than risk building on a stale/diverged seed, per the note in prior cycles that this branch sometimes gets seeded from an older point.
- Verified the open-PR backlog live via GitHub MCP tools (see banner above), not from any carried-over list.
- Baseline **before any changes**: `uv sync --all-extras && uv run pytest tests/ -v` → **177 passed**; `uv run ruff check .`, `uv run black --check .`, `uv run isort --check .`, `uv run mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip`, `uv run pre-commit run --all-files` → all clean.
- Baseline: `npm -C frontend ci && npm -C frontend run test` → **29 passed (5 files)**; `npm -C frontend run lint` and `npm -C frontend run build` → clean.
- Python dependency audit: `uv pip list --outdated` cross-checked with `uv tree --invert` to confirm which outdated packages are direct vs. transitive-only, and which transitive majors (e.g. `opencv-python`, `antlr4-python3-runtime`) are pinned by a parent package's compatibility range (`docling`/`rapidocr`/`omegaconf`) rather than by our own constraints.
- Frontend dependency audit: `npm -C frontend audit`, `npm -C frontend outdated`, excluding the 2 packages already covered by open Dependabot PRs (`globals`, `vite`).
- Security audit: `uv export --format requirements-txt --no-hashes` + `uv run --with pip-audit pip-audit -r <export> --desc` (project's own Python 3.12 interpreter, not a fresh resolve against the live index — a bare `pip-audit -r <export>` still fails trying to resolve point releases newer than what's published upstream, same issue noted in every prior cycle); `npm -C frontend audit`.
- Re-verified the chromadb `PYSEC-2026-311` finding against current `ingestion.py`: grepped for `Chroma`/`HttpClient`/`PersistentClient`/`trust_remote_code` — still only `chromadb.PersistentClient` (embedded, on-disk) at `ingestion.py:123` and `:760`, no server component, no `trust_remote_code`. Confirmed via `pip index versions chromadb` that `1.5.9` is still the latest release — no fix exists upstream yet.
- Re-verified the cryptography `PYSEC-2026-3552` finding: grepped the codebase for `pkcs7`/`cryptography` usage directly — none found; `cryptography` is transitive-only via `google-auth`, which uses it for JWT/service-account signing, not S/MIME `EnvelopedData` decryption. Confirmed `50.0.0` (the fix) is available via `pip index versions cryptography` but not applied — see Major upgrades below.

### Fixes applied
No pre-existing failures found — baseline was fully green (177 pytest, all lint/format/type checks clean, frontend 29 tests/lint/build clean). Applied one real security fix (`pypdf`), one transitive security fix (`nanoid` via `npm audit fix`), and a batch of routine patch/minor dependency bumps.

### Security findings

**`pip-audit` (project interpreter, `--desc`)** — **4 known vulnerabilities in 3 packages** found before fixes:

| Package | Version | ID | Severity/notes | Resolution |
|---|---|---|---|---|
| `pypdf` | 6.14.2 | PYSEC-2026-3655 | Crafted PDF with an oversized `/ToUnicode` font entry causes large memory consumption during text extraction | **Fixed** — upgraded to 6.15.0 |
| `pypdf` | 6.14.2 | PYSEC-2026-3656 | Crafted PDF with oversized font-width entries causes long runtimes / large memory consumption during text extraction | **Fixed** — upgraded to 6.15.0 |
| `chromadb` | 1.5.9 | PYSEC-2026-311 | Pre-auth code injection via `trust_remote_code` on the Chroma HTTP server's collections endpoint | **Not fixable** — 1.5.9 still latest on PyPI; **not reachable** in this app (embedded `PersistentClient` only, no HTTP server, `trust_remote_code` never set) |
| `cryptography` | 49.0.0 | PYSEC-2026-3552 | Bleichenbacher-style oracle in `pkcs7_decrypt_der`/`_pem`/`_smime` against attacker-supplied S/MIME `EnvelopedData` | **Fix requires major bump (50.0.0)** — not applied, see Major upgrades below; **not reachable** (transitive-only via `google-auth`, no PKCS#7/S-MIME usage in this codebase) |

`pypdf` is a **new, directly relevant** finding this cycle — both CVEs are parser-triggered DoS conditions reachable through this app's own PDF ingestion path (`ingestion.py`, `documents/IAEA/`), so this was treated as a priority fix, not just a routine bump.

**`npm -C frontend audit`** — **1 high-severity vulnerability** found before fixes:

| Package | Version | Severity | Advisory | Resolution |
|---|---|---|---|---|
| `nanoid` | 3.3.16 | High | GHSA-2v37-7h3g-55p8 — custom ID generators can loop indefinitely when size is 0 | **Fixed** — 3.3.18, via `npm audit fix` (transitive via `postcss`←`vite`; only `nanoid`'s lockfile entry changed, no `package.json` range edits, no platform-optional packages actually installed) |

After fixes: `npm -C frontend audit` → **0 vulnerabilities**.

### Dependency updates

**Python backend** — applied via one batched `uv lock --upgrade-package <name> ...` call (each package named explicitly, never a blanket `uv lock --upgrade`), all within `pyproject.toml`'s existing `>=` floors — **no `pyproject.toml` edits needed**:

| Package | Before | After | Type | Notes |
|---|---|---|---|---|
| `pypdf` | 6.14.2 | 6.15.0 | minor | **security fix**, see above |
| `langchain` | 1.3.14 | 1.3.15 | patch | |
| `langchain-core` | 1.5.3 | 1.5.4 | patch | |
| `langchain-google-genai` | 4.3.2 | 4.3.3 | patch | |
| `langchain-openai` | 1.4.1 | 1.4.3 | patch | |
| `langgraph` | 1.2.10 | 1.2.11 | patch | |
| `langgraph-checkpoint` | 4.1.1 | 4.2.0 | minor | |
| `langsmith` | 0.10.16 | 0.10.18 | patch | |
| `docling` | 2.118.0 | 2.119.0 | patch | confirmed `opencv-python` stayed at `4.13.0.92` — same trap avoided as every prior cycle |
| `docling-core` | 2.90.0 | 2.91.0 | patch | pulled transitively by docling bump |
| `docling-ibm-models` | 3.13.3 | 3.14.0 | minor | |
| `docling-parse` | 7.10.0 | 7.12.1 | minor | |
| `docling-slim` | 2.118.0 | 2.119.0 | patch | pulled in two new small transitive deps, `olefile` 0.47 and `python-oxmsg` 0.0.2 (Outlook `.msg` parsing support) — reviewed, both small/uncontroversial |
| `google-auth` | 2.56.2 | 2.56.3 | patch | |
| `google-genai` | 2.16.0 | 2.17.0 | minor | |
| `googleapis-common-protos` | 1.75.0 | 1.75.1 | patch | |
| `greenlet` | 3.5.4 | 3.5.5 | patch | |
| `huggingface-hub` | 1.26.0 | 1.27.0 | minor | |
| `mail-parser` | 4.5.0 | 4.6.1 | minor | |
| `marko` | 2.2.3 | 2.2.4 | patch | |
| `numpy` | 2.5.1 | 2.5.2 | patch | |
| `platformdirs` | 4.11.0 | 4.11.2 | patch | |
| `pybase64` | 1.4.3 | 1.5.0 | minor | |
| `pydantic-settings` | 2.14.2 | 2.15.0 | minor | |
| `python-discovery` | 1.5.1 | 1.5.2 | patch | |
| `setuptools` | 83.0.0 | 84.0.0 | minor | |
| `soupsieve` | 2.9.1 | 2.9.2 | patch | |
| `sqlalchemy` | 2.0.51 | 2.0.52 | patch | |
| `starlette` | 1.4.1 | 1.6.0 | minor (2 releases) | transitive via `fastapi`, within its allowed range |
| `typing-inspection` | 0.4.2 | 0.4.4 | patch | |
| `charset-normalizer` | 3.4.9 | 3.5.0 | minor | |
| `ruff` (dev) | 0.16.1 | 0.16.2 | patch | |
| `pre-commit` (dev) | 4.6.1 | 4.6.2 | patch | |
| `virtualenv` (dev) | 21.7.1 | 21.7.4 | patch | |
| `mpmath`, `packaging`, `pydantic-core`, `tokenizers`, `typer` | — | — | — | requested but did not move — held at current versions by other packages' compatibility constraints elsewhere in the tree; not a problem, just noting they weren't silently skipped |

**Frontend** — no `package.json` range bumps this cycle (the two outdated-but-safe direct deps, `globals` and `vite`, are both already covered by open Dependabot PRs #80/#79 and were deliberately left alone to avoid a conflicting bump). Only the `nanoid` security fix above touched `frontend/package-lock.json`.

### Major upgrades — flagged, NOT applied

| Package | Current | Available | Why held back |
|---|---|---|---|
| `cryptography` (Python, transitive via `google-auth`) | 49.0.0 | 50.0.0 | Major; fixes PYSEC-2026-3552 but assessed not reachable in this app (see Security findings) — carried over from 2026-08-05, still needs a dedicated review rather than a drive-by major bump |
| `opencv-python` (Python, transitive via `docling`/`rapidocr`) | 4.13.0.92 | 5.0.0.93 | Major; known breaking-change risk for docling's OCR path — held back every cycle since 2026-07-08 |
| `semchunk` (Python, transitive via `docling`) | 3.2.5 | 4.1.1 | Major; carried over from 2026-07-15 |
| `websockets` (Python, transitive) | 15.0.1 | 17.0.1 | Major (two majors behind); carried over, no security relevance found this cycle |
| `transformers` (Python, transitive via `docling`/`torch`) | 5.8.1 | 5.15.0 | Large jump tied to `docling`/`torch` compatibility — deferred pending dedicated review, carried over from 2026-07-15, gap has grown further this cycle |
| `openai` (Python, transitive via `langchain-openai`) | 2.53.0 | 3.0.0 | **New this cycle** — major SDK rewrite; `langchain-openai` 1.4.3's pin did not pull it in, so left alone pending confirmation `langchain-openai` supports it |
| `xxhash` (Python, transitive via `langgraph`/`langsmith`) | 3.8.1 | 4.0.0 | **New this cycle** — major; no CVE driving it, deferred |
| `antlr4-python3-runtime` (Python, transitive via `omegaconf`←`rapidocr`←`docling`) | 4.9.3 | 4.13.2 | Large jump, transitive-pinned by `omegaconf`'s compatibility range — not touched directly, same category of risk as `opencv-python` |
| `ast-serialize` (Python, transitive via `mypy`, dev-only) | 0.6.0 | 0.8.0 | 0.x "zero-ver" jump, breaking-change-equivalent per this project's own convention (see `eslint-plugin-react-refresh` below) — dev-only, low risk, but held back pending a deliberate bump |
| `globals` (frontend) | 17.7.0 | 17.11.0 | Major — Dependabot PR **#80** covers 17.7.0→17.9.0 only; a residual gap to 17.11.0 will remain even after that PR merges — flagging for a follow-up bump next cycle |
| `vite` (frontend) | 8.2.0 | 8.2.1 | Patch — already covered by open Dependabot PR **#79**, not duplicated here |
| `typescript` (frontend) | 6.0.3 | 7.0.2 | Major (TS7 "Corsa" native compiler rewrite) — **no longer covered by any open Dependabot PR** (the prior PR #66 that tracked this is gone from the open list, presumably closed without merging) — re-flagging as an outstanding, currently-untracked major |
| `eslint-plugin-react-refresh` (frontend) | 0.4.26 | 0.5.4 | 0.x "minor" that is breaking-change-equivalent per semver-zero convention — **no longer covered by any open Dependabot PR** (prior PR #72 is gone from the open list) — re-flagging as outstanding |

### Post-change verification
All checks re-run after dependency bumps, everything green:
- `uv run pytest tests/ -v` → **177 passed**
- `uv run ruff check .` → clean
- `uv run black --check .` → clean
- `uv run isort --check .` → clean
- `uv run mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip` → clean
- `uv run pre-commit run --all-files` → clean (black, isort)
- `npm -C frontend run test` → **29 passed (5 files)**
- `npm -C frontend run lint` → clean
- `npm -C frontend run build` → clean
- `npm -C frontend audit` → 0 vulnerabilities (down from 1)
- Confirmed via `git diff --stat` that only `uv.lock` and `frontend/package-lock.json` changed — no `pyproject.toml` or `package.json` range edits were needed, and no env vars were added (`.env.example` untouched)

---

## 2026-08-05

> **⚠️ Open-PR backlog — verified fresh via `mcp__github__list_pull_requests` (state=open), not assumed from any prior note.** 12 PRs are currently open against this repo. Against `staging`: **#74** (prior weekly-maintenance cycle, "2026-07-29") is still open/unmerged; **#71** (docs: fix documentation drift) is still open; and 9 Dependabot PRs are open — **#73** (`jsdom` 28.1.0→30.0.0, now a bigger major than the 29.1.1 seen two cycles ago), **#72** (`eslint-plugin-react-refresh` 0.4.26→0.5.3), **#69** (`@testing-library/jest-dom` 6.9.1→7.0.0), **#67** (`globals` 16.5.0→17.7.0), **#66** (`typescript` 6.0.3→7.0.2), and GitHub Actions bumps **#65** (`actions/checkout` 6→7), **#64** (`actions/github-script` 7→9), **#63** (`actions/setup-node` 6→7), **#62** (`actions/setup-python` 6→7). Separately, **#75** (docs fix) is open against `master` directly. None of #74's dependency bumps have landed on `staging`, so — same as every prior cycle — this audit was run against the real, current `origin/staging` tip (`1a4a6ce`), not assumed-merged prior work. **Every package covered by an open Dependabot PR above was explicitly excluded from this cycle's update pass** to avoid duplicate/conflicting bumps landing out of order (see Dependency updates below for confirmation none of those five npm packages were touched here). Recommend the user merge or close #74, #71, #75, and the Dependabot backlog before the next cycle — this note has repeated for three cycles running now and the backlog keeps growing.

### Checks performed
- Fetched `origin/staging`, diffed local branch both directions (`git log claude/modest-faraday-f8vh9h..origin/staging` / reverse) — confirmed no non-merge commits unique to the local branch, then reset the working branch to `origin/staging`'s actual tip (`1a4a6ce`)
- Verified the open-PR backlog live via GitHub MCP tools (see banner above) rather than trusting any carried-over list
- Baseline **before any changes**: `uv sync --all-extras && uv run pytest tests/ -v` → **177 passed**
- Baseline: `uv run ruff check .`, `uv run black --check .`, `uv run isort --check .`, `uv run mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip`, `uv run pre-commit run --all-files` → all clean, no pre-existing issues
- Baseline: `npm -C frontend ci && npm -C frontend run test` → **29 passed (5 files)**; `npm -C frontend run lint` and `npm -C frontend run build` → clean
- Python dependency audit: `uv pip list --outdated` cross-checked with `uv tree --invert` for transitively-constrained packages (e.g. confirmed `cryptography` and `aiohttp` are transitive-only, via `google-auth` and `kubernetes`/`langchain-community` respectively)
- Frontend dependency audit: `npm -C frontend outdated`, excluding the 5 packages already covered by open Dependabot PRs (#73, #72, #69, #67, #66)
- Security audit: `uv export --format requirements-txt --no-hashes` + `uv run --with pip-audit pip-audit -r <export>` (project's own Python 3.12 interpreter, not a fresh resolve — same environment-scan approach as prior cycles, since resolving the raw export against the live PyPI index still fails on point releases newer than what's published upstream); `npm -C frontend audit --json`
- Re-verified the chromadb `PYSEC-2026-311` finding against the current `ingestion.py`: grepped for `Chroma`/`HttpClient`/`PersistentClient`/`trust_remote_code` — still only `chromadb.PersistentClient` and `langchain_chroma.Chroma` embedded usage, no server component, no `trust_remote_code`. Finding still present upstream (confirmed via `pip index versions chromadb`, latest is still 1.5.9) and still not reachable in this app.

### Fixes applied
No pre-existing failures found — baseline was fully green (177 pytest, all lint/format/type checks clean, frontend 29 tests/lint/build clean). Applied targeted dependency bumps and security fixes only (see below).

### Dependency updates

**Python backend** — applied via `uv lock --upgrade-package <name>` one package at a time (never a blanket `uv lock --upgrade`), all within `pyproject.toml`'s existing `>=` floors — **no `pyproject.toml` edits were needed**:

| Package | Before | After | Type | Notes |
|---|---|---|---|---|
| `aiohttp` | 3.14.1 | 3.14.3 | patch | fixes 3 CVEs, see Security findings |
| `fastapi` | 0.139.2 | 0.141.1 | minor | |
| `langchain-core` | 1.5.0 | 1.5.3 | patch | |
| `langchain-google-genai` | 4.3.1 | 4.3.2 | patch | |
| `langchain-openai` | 1.4.0 | 1.4.1 | patch | |
| `langgraph` | 1.2.9 | 1.2.10 | patch | |
| `langsmith` | 0.9.5 | 0.10.16 | minor (transitive) | |
| `uvicorn` | 0.51.0 | 0.52.1 | minor | |
| `redis` | 8.0.1 | 8.1.0 | minor | |
| `docling` | 2.114.0 | 2.118.0 | minor | confirmed via lockfile diff that `opencv-python` stayed at `4.13.0.92` — same trap avoided as every prior cycle |
| `docling-core` | 2.87.1 | 2.90.0 | minor | pulled transitively by docling bump |
| `docling-slim` | 2.114.0 | 2.118.0 | minor | pulled transitively by docling bump |
| `docling-parse` | 7.4.0 | 7.10.0 | minor | |
| `doclang` | 0.7.0 | 0.7.3 | patch | dropped an unused optional dep (`saxonche`) upstream — not our change |
| `openai` | 2.47.0 | 2.53.0 | minor | |
| `google-auth` | 2.55.1 | 2.56.2 | minor | |
| `google-genai` | 2.10.0 | 2.16.0 | minor | |
| `huggingface-hub` | 1.21.0 | 1.26.0 | minor | |
| `hf-xet` | 1.5.1 | 1.6.0 | minor | |
| `grpcio` | 1.81.1 | 1.83.0 | minor | |
| `kubernetes` | 36.0.2 | 36.0.3 | patch | |
| `onnxruntime` | 1.27.0 | 1.28.0 | minor | |
| `numpy` | 2.5.0 | 2.5.1 | patch | |
| `pandas` | 3.0.3 | 3.0.5 | patch | |
| `pypdfium2` | 5.11.0 | 5.12.1 | minor | |
| `pylatexenc` | 2.10 | 2.11 | minor | |
| `filelock` | 3.29.4 | 3.32.2 | minor | |
| `fsspec` | 2026.6.0 | 2026.7.0 | minor | |
| `soupsieve` | 2.8.4 | 2.9.1 | minor | |
| `starlette` | 1.3.1 | 1.4.1 | minor | |
| `regex` | 2026.6.28 | 2026.7.19 | minor | |
| `typing-extensions` | 4.15.0 | 4.16.0 | minor | |
| `typer` | 0.24.2 | 0.26.8 | minor | |
| `platformdirs` | 4.10.0 | 4.11.0 | minor | |
| `pydantic-core`, `tokenizers`, `mpmath`, `antlr4-python3-runtime` | — | — | — | already pulled to latest transitively by the bumps above; no separate action needed |
| `uuid-utils` | 0.16.2 | 0.17.0 | minor | |
| `python-discovery` | 1.4.2 | 1.5.1 | minor | |
| `mail-parser` | 4.4.0 | 4.5.0 | minor | |
| `faker` (dev) | 40.28.0 | 40.36.0 | minor | |
| `colorlog` | 6.10.1 | 6.12.0 | minor | |
| `annotated-types` | 0.7.0 | 0.8.0 | minor | |
| `annotated-doc` | 0.0.4 | 0.0.5 | patch | |
| `anyio` | 4.14.1 | 4.14.2 | patch | |
| `certifi` | 2026.6.17 | 2026.7.22 | patch | |
| `cffi` | 2.0.0 | 2.1.1 | minor | |
| `charset-normalizer` | 3.4.7 | 3.4.9 | patch | |
| `greenlet` | 3.5.3 | 3.5.4 | patch | |
| `xxhash` | 3.8.0 | 3.8.1 | patch | |
| `yarl` | 1.24.2 | 1.24.5 | patch | |
| `types-requests` (dev) | 2.33.0.20260518 | 2.33.0.20260712 | patch | |
| `virtualenv` (dev) | 21.5.1 | 21.7.1 | minor | |
| `ruff` (dev) | 0.15.22 | 0.16.1 | minor | |
| `tqdm` | 4.68.3 | 4.70.0 | minor | |
| `opentelemetry-api`/`-sdk`/`-proto`/`-exporter-otlp-proto-common`/`-exporter-otlp-proto-grpc`/`-semantic-conventions` | 1.43.0 (0.64b0) | 1.44.0 (0.65b0) | minor | bumped as a set |

**Frontend** — applied via `npm -C frontend update` (package.json semver ranges unchanged, `package-lock.json` refreshed only), explicitly excluding the 5 packages already covered by open Dependabot PRs (`jsdom`, `eslint-plugin-react-refresh`, `@testing-library/jest-dom`, `globals`, `typescript`):

| Package | Before | After | Type |
|---|---|---|---|
| `@playwright/test` / `playwright` / `playwright-core` | 1.61.1 | 1.62.1 | patch |
| `@testing-library/user-event` | 14.6.1 | 14.6.3 | patch |
| `@types/react` | 19.2.17 | 19.2.18 | patch |
| `@types/react-dom` | 19.2.3 | 19.2.4 | patch |
| `@typescript-eslint/eslint-plugin` | 8.65.0 | 8.66.0 | minor |
| `@typescript-eslint/parser` | 8.65.0 | 8.66.0 | minor |
| `@vitejs/plugin-react` | 6.0.4 | 6.0.5 | patch |
| `eslint` | 10.7.0 | 10.8.0 | minor |
| `vite` | 8.1.5 | 8.2.0 | minor |
| `brace-expansion` (transitive, via `eslint`→`minimatch`) | 5.0.7 | 5.0.9 | patch — via `npm audit fix`, security fix |
| `postcss` (transitive, via `vite`) | 8.5.22 | 8.5.25 | patch — via `npm audit fix`, security fix |
| `undici` (transitive, via `jsdom`) | 7.28.0 | 7.29.0 | patch — via `npm audit fix`, security fix (fixed without touching `jsdom` itself, which stays on the Dependabot PR #73 track) |

### Security findings

**`npm -C frontend audit`** — before fixes: **3 vulnerabilities (1 moderate, 2 high)**, all with non-breaking fixes available via `npm audit fix` (no `package.json` range edits, no major bumps pulled in):

| Package | Version | Severity | Advisory | Resolution |
|---|---|---|---|---|
| `brace-expansion` | 5.0.7 | High | GHSA-mh99-v99m-4gvg / GHSA-rgw5-rvv9-x895 — DoS via unbounded expansion/intermediate arrays | **Fixed** — 5.0.9 |
| `postcss` | 8.5.22 | Moderate | GHSA-fxqj-rqcc-2cmp — incomplete fix of prior sourceMappingURL path-read issue | **Fixed** — 8.5.25 |
| `undici` | 7.28.0 | High | GHSA-4cwx-7wf7-3272 (+3 related moderate advisories) — cross-user cache info disclosure / request smuggling in Node's fetch stack | **Fixed** — 7.29.0 (patch bump only; did not require touching `jsdom`, which is intentionally left to Dependabot PR #73) |

After fixes: **`npm -C frontend audit` → 0 vulnerabilities.**

**Python (`pip-audit` against the exported `uv.lock` reqs, resolved with the project's own Python 3.12 interpreter via `uv run --with pip-audit`)** — before fixes: **5 known vulnerabilities in 3 packages**:

| Package | Version | ID | Severity/notes | Resolution |
|---|---|---|---|---|
| `aiohttp` | 3.14.1 | PYSEC-2026-3545 | Out-of-bounds heap read in the C response parser building an error message for a malformed response — client-side DoS | **Fixed** — upgraded to 3.14.3 |
| `aiohttp` | 3.14.1 | PYSEC-2026-3546 | Request-smuggling risk via a WebSocket-upgrade edge case in the HTTP parsers | **Fixed** — upgraded to 3.14.2+ |
| `aiohttp` | 3.14.1 | PYSEC-2026-3547 | Client decompresses RSV1-flagged frames even without `permessage-deflate` negotiated — CPU/memory amplification risk | **Fixed** — upgraded to 3.14.2+ |
| `chromadb` | 1.5.9 | PYSEC-2026-311 | Pre-auth code injection via `trust_remote_code` on the Chroma HTTP server's `/api/v2/.../collections` endpoint | **Not fixable** — 1.5.9 is still the latest release on PyPI as of this cycle (re-confirmed via `pip index versions chromadb`); no patched version exists |
| `cryptography` | 49.0.0 | PYSEC-2026-3552 | Bleichenbacher-style timing/error oracle in `pkcs7_decrypt_der`/`_pem`/`_smime` against attacker-supplied `EnvelopedData` — requires an app that auto-decrypts untrusted S/MIME and reflects the outcome | **Fix requires a major bump (50.0.0)** — see Major upgrades table; not applied this cycle, see risk assessment below |

**Risk assessment — chromadb PYSEC-2026-311 (remaining, unpatched upstream, re-verified this cycle):** re-grepped `ingestion.py` and `graph/` for `Chroma`/`HttpClient`/`PersistentClient`/`trust_remote_code` — the code still only ever constructs `chromadb.PersistentClient` and `langchain_chroma.Chroma` as an embedded, on-disk, in-process client against `_CHROMA_DIR`. No standalone Chroma HTTP/gRPC server is started anywhere in this codebase, and no code path sets `trust_remote_code`. **Still assessed as not reachable in this app's current usage.** Same conclusion as the 2026-07-08/07-15/07-22 cycles; will keep re-checking each cycle (and via `weekly-audit.yml`) until a fix ships.

**Risk assessment — cryptography PYSEC-2026-3552 (fix exists at 50.0.0, held back as a major):** the vulnerable functions (`pkcs7_decrypt_der`/`_pem`/`_smime`) decrypt attacker-supplied S/MIME `EnvelopedData` and are only exploitable by an application that does that and reflects the outcome (e.g. a mail gateway). Grepped the codebase for `cryptography`/`pkcs7` usage directly — none found; `cryptography` is a transitive-only dependency pulled in by `google-auth` (for JWT/service-account signing), which never touches PKCS#7/S-MIME. **Assessed as not reachable in this app.** Flagged for a dedicated `cryptography` major-version review rather than silently applied, per this cycle's policy of holding back majors even when they carry a security fix, given the low practical exploitability here.

### Major upgrades — flagged, NOT applied

| Package | Current | Available | Why held back |
|---|---|---|---|
| `cryptography` (Python, transitive via `google-auth`) | 49.0.0 | 50.0.0 | Major version; fixes PYSEC-2026-3552 but assessed not reachable in this app (see risk assessment above) — needs a dedicated review rather than a drive-by major bump |
| `opencv-python` (Python, transitive via `docling`/`rapidocr`) | 4.13.0.92 | 5.0.0.93 | Major; known breaking-change risk for docling's OCR path — held back every cycle since 2026-07-08, re-confirmed this cycle that the `docling` minor bump does not pull it in |
| `semchunk` (Python, transitive via `docling`) | 3.2.5 | 4.1.1 | Major; carried over from the 2026-07-15 cycle |
| `websockets` (Python, transitive) | 15.0.1 | 17.0.1 | Major (two majors behind); carried over, no security relevance found this cycle |
| `transformers` (Python, transitive via `docling`/`torch`) | 5.8.1 | 5.14.1 | Large jump (12+ releases) tied to `docling`/`torch` compatibility — deferred pending dedicated review, carried over from 2026-07-15 |
| `@testing-library/jest-dom` (frontend) | 6.9.1 | 7.0.0 | Major — **already covered by open Dependabot PR #69**, not duplicated here |
| `globals` (frontend) | 16.5.0 | 17.7.0 | Major — **already covered by open Dependabot PR #67**, not duplicated here (flagged every cycle since 2026-06-17) |
| `jsdom` (frontend) | 28.1.0 | 30.0.1 | Major — **already covered by open Dependabot PR #73** (now targeting 30.0.0, a bigger jump than the 29.1.1 seen at the 2026-07-15 cycle); not duplicated here. The `undici` security fix above was applied independently without needing this bump. |
| `eslint-plugin-react-refresh` (frontend) | 0.4.26 | 0.5.3 | 0.x "minor" that is breaking-change-equivalent per semver-zero convention — **already covered by open Dependabot PR #72**, not duplicated here |
| `typescript` (frontend) | 6.0.3 | 7.0.2 | Major (TS7 "Corsa" native compiler rewrite) — **already covered by open Dependabot PR #66**, not duplicated here |
| `torch` / `torchvision` | 2.13.0 / 0.28.0 | — (current) | Not flagged this cycle — already at latest, no action needed |

### Post-change verification
All checks re-run after dependency bumps, everything green:
- `uv run pytest tests/ -v` → **177 passed**
- `uv run ruff check .` → clean
- `uv run black --check .` → clean
- `uv run isort --check .` → clean
- `uv run mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip` → clean
- `uv run pre-commit run --all-files` → clean (black, isort)
- `npm -C frontend run test` → **29 passed (5 files)**
- `npm -C frontend run lint` → clean
- `npm -C frontend run build` → clean
- `npm -C frontend audit` → 0 vulnerabilities (down from 3)
- Confirmed via diff that only `uv.lock` and `frontend/package-lock.json` changed — no `pyproject.toml` or `package.json` range edits were needed, and no env vars were added (`.env.example` untouched)

---

## 2026-07-22

> **⚠️ Open-PR backlog — action needed.** Five PRs from prior maintenance cycles are still open and unmerged against `staging`: **#56** (staging→master release merge), **#57** (2026-07-08 maintenance), **#58** (docs), **#59** (2026-07-15 maintenance), **#60** (docs). Because none of these has landed, `staging`'s tip going into this cycle was still the 2026-06-17 entry below — none of the 06-24, 07-01, 07-08, or 07-15 cycles' changes are actually present on `staging`. This audit was performed against the real, current `origin/staging` tip (not assumed-merged prior PRs). Every additional unmerged maintenance PR compounds the backlog and risks conflicting/duplicate dependency bumps landing out of order. **Recommendation: review and merge (or explicitly close) #56–#60 before the next cycle** so future audits start from a moving baseline instead of stacking on top of each other.

### Checks performed
- Fetched `origin/staging` and reset the working branch to its actual current tip (verified, not assumed)
- Baseline run **before any changes**: `uv sync --all-extras && uv run pytest tests/ -v` → **177 passed**
- Baseline run: `npm -C frontend ci && npm -C frontend run test && npm -C frontend run lint && npm -C frontend run build` → **29 tests passed (5 files)**, lint clean, build clean
- Also ran the full CI lint/type set locally (`ruff check`, `black --check`, `isort --check`, `mypy`, `pre-commit run --all-files`) — all clean on baseline, no pre-existing issues found
- Python dependency audit: `uv pip list --outdated` reviewed against `pyproject.toml` floors
- Frontend dependency audit: `npm -C frontend outdated`
- Security audit: `npm -C frontend audit` and `uv run --with pip-audit pip-audit -r <exported uv.lock requirements>` (project interpreter, not global)

### Fixes applied
No pre-existing failures found — baseline was fully green, nothing to fix. Applied targeted dependency bumps only (see below).

### Dependency updates

**Python backend** — applied via `uv lock --upgrade-package <name>` one at a time (never a blanket `uv lock --upgrade`), all within `pyproject.toml`'s existing `>=` floors:

| Package | Before | After | Type | Notes |
|---|---|---|---|---|
| `fastapi` | 0.139.0 | 0.139.2 | patch | |
| `langchain` | 1.3.11 | 1.3.14 | patch | |
| `langchain-core` | 1.4.8 | 1.5.0 | minor | pulled transitively by langchain bump |
| `langchain-google-genai` | 4.2.6 | 4.3.1 | minor | |
| `langchain-mistralai` | 1.1.5 | 1.1.6 | patch | |
| `langchain-openai` | 1.3.3 | 1.4.0 | minor | pulled `openai` 2.44.0 → 2.47.0 transitively |
| `langgraph` | 1.2.7 | 1.2.9 | patch | |
| `uvicorn` | 0.49.0 | 0.51.0 | minor | |
| `mypy` (dev) | 2.1.0 | 2.3.0 | minor | |
| `pre-commit` (dev) | 4.6.0 | 4.6.1 | patch | |
| `ruff` (dev) | 0.15.20 | 0.15.22 | patch | |
| `pyasn1` | 0.6.3 | 0.6.4 | patch | fixes 3 CVEs, see Security findings |
| `setuptools` | 81.0.0 | 83.0.0 | minor | fixes 1 CVE, see Security findings |
| `torch` | 2.12.1 | 2.13.0 | minor | fixes 1 CVE, see Security findings |
| `torchvision` | 0.27.1 | 0.28.0 | minor | pulled transitively by torch bump |

`docling` (2.108.0 → 2.114.0 available) was **deliberately left untouched this cycle** — it and `rapidocr` sit upstream of `opencv-python`, which currently has a major-version jump available (4.13.0.92 → 5.0.0.93). A `docling` bump was not attempted this cycle to avoid risking that transitive major landing unreviewed; confirmed via lockfile diff that `opencv-python` stayed at `4.13.0.92` throughout.

**Frontend** — applied via `npm -C frontend update` (package.json semver ranges unchanged, `package-lock.json` refreshed only):

| Package | Before | After | Type |
|---|---|---|---|
| `@typescript-eslint/eslint-plugin` | 8.62.1 | 8.65.0 | minor |
| `@typescript-eslint/parser` | 8.62.1 | 8.65.0 | minor |
| `@vitejs/plugin-react` | 6.0.3 | 6.0.4 | patch |
| `eslint` | 10.6.0 | 10.7.0 | minor |
| `react` | 19.2.7 | 19.2.8 | patch |
| `react-dom` | 19.2.7 | 19.2.8 | patch |
| `vite` | 8.1.2 | 8.1.5 | patch |
| `vitest` | 4.1.9 | 4.1.10 | patch |

### Security findings

`npm -C frontend audit`: **0 vulnerabilities.**

`pip-audit` against the exported `uv.lock` (via `uv run --with pip-audit pip-audit -r <export>`, project interpreter):

Before fixes — 7 known vulnerabilities in 4 packages:

| Package | Version | ID | Severity/notes | Resolution |
|---|---|---|---|---|
| `torch` | 2.12.1 | PYSEC-2025-194 | Memory corruption in `torch.jit.script`, publicly disclosed exploit, requires local access | **Fixed** — upgraded to 2.13.0 |
| `setuptools` | 81.0.0 | PYSEC-2026-3447 | Unicode NFC/NFD filename-normalization bypass of `MANIFEST.in` excludes during sdist build (macOS APFS/HFS+ only) | **Fixed** — upgraded to 83.0.0 |
| `pyasn1` | 0.6.3 | PYSEC-2026-3455 / -3456 / -3457 | 3× algorithmic-complexity DoS in BER/CER/DER decoding of untrusted ASN.1 (long-form tags, OID arcs, `REAL` exponent) | **Fixed** — upgraded to 0.6.4 |
| `chromadb` | 1.5.9 | PYSEC-2026-311 | Pre-auth code injection via `trust_remote_code` on the Chroma HTTP server's `/api/v2/.../collections` endpoint | **Not directly fixable** — no fix version published yet (1.5.9 is the latest release on PyPI as of this cycle; confirmed via `pip index versions`) |

**Risk assessment — chromadb PYSEC-2026-311 (remaining, unpatched upstream):** The vulnerable surface is the standalone Chroma HTTP/gRPC server accepting a `trust_remote_code` flag on collection creation. This app never runs that server component — `ingestion.py` only ever instantiates `chromadb.PersistentClient` / `langchain_community.vectorstores.Chroma` embedded in-process against a local on-disk directory (`_CHROMA_DIR`); no Chroma server process is started and no such HTTP endpoint is exposed by this application. **Assessed as not reachable in this app's current usage.** Recommend re-checking each cycle until a fix version ships, in case usage patterns change (e.g. a future move to a networked Chroma server).

### Major upgrades — flagged, NOT applied

| Package | Current | Available | Why held back |
|---|---|---|---|
| `docling` (Python) | 2.108.0 | 2.114.0 | Minor version itself, but sits upstream of `opencv-python`'s pending major (below) via `rapidocr`; held back this cycle out of caution rather than bump-and-hope — needs a dedicated review of the OCR dependency chain before touching |
| `opencv-python` (Python, transitive via docling/rapidocr) | 4.13.0.92 | 5.0.0.93 | Major version bump; known breaking-change risk for docling's OCR path — do not pull in via a blanket `uv lock --upgrade` |
| `@testing-library/jest-dom` (frontend) | 6.9.1 | 7.0.0 | Major; requires reviewing breaking changes to matcher API before adopting |
| `globals` (frontend) | 16.5.0 | 17.7.0 | Major; flagged in the 2026-06-17 cycle too, still not blocking (ESLint 10 supports both) — revisit if it keeps recurring |
| `jsdom` (frontend) | 28.1.0 | 29.1.1 | Major; test-environment dependency, needs a dedicated compatibility check with vitest 4.x before bumping |
| `eslint-plugin-react-refresh` (frontend) | 0.4.26 | 0.5.3 | 0.x → 0.x "minor" that is breaking-change-equivalent per semver-zero convention; caret range (`^0.4.24`) correctly excludes it from `npm update` |
| `typescript` (frontend) | 6.0.3 | 7.0.2 | Major; package.json pins `~6.0.0` deliberately — needs its own upgrade cycle given TS 7's compiler rewrite |

### Post-change verification
All checks re-run after dependency bumps, everything green:
- `uv run pytest tests/ -v` → **177 passed**
- `uv run ruff check .` → clean
- `uv run black --check .` → clean
- `uv run isort --check .` → clean
- `uv run mypy api/main.py api/rate_limit.py tests/test_api.py --follow-imports=skip` → clean
- `uv run pre-commit run --all-files` → clean
- `npm -C frontend run test` → **29 passed (5 files)**
- `npm -C frontend run lint` → clean
- `npm -C frontend run build` → clean
- Confirmed via `git diff --stat` that only `uv.lock` and `frontend/package-lock.json` changed — no `pyproject.toml` or `package.json` range edits were needed
## 2026-07-15

### Checks performed
- Branch created from latest `origin/staging` tip (`885e373`). Note: PR #57 (2026-07-08 maintenance) and PR #58 (docs) are still open/unmerged against `staging`, so this cycle's "before" state does not include their changes — a fresh dependency audit was run rather than assuming #57's bumps already landed.
- Baseline (before any changes):
  - `uv sync --all-extras` + `uv run pytest tests/ -v` → **177 passed**
  - `npm -C frontend ci` + `npm -C frontend run test` → **29 passed**; `npm run lint` and `npm run build` clean
  - No pre-existing test/lint/build failures found.
- CI health: last workflow runs directly on `staging` (`chore: merge all open PRs (#35–#55) into master`, 2026-07-06T11:49:57Z and the preceding weekly-maintenance-check run) are all `completed` / `success`. Staging CI is green.
- `uv pip list --outdated`, `npm -C frontend outdated` reviewed for the full dependency surface.

### Fixes applied

**Python** (`uv.lock`, applied with `uv lock --upgrade-package <name>` per package, one command covering all safe targets at once to avoid a blanket `uv lock --upgrade` — same opencv-python trap called out in the 2026-07-08 cycle was checked for and did **not** trigger this time):

| Package | Before | After |
|---|---|---|
| `docling` | 2.108.0 | 2.113.0 |
| `docling-core` | 2.85.0 | 2.87.1 |
| `docling-slim` | 2.108.0 | 2.113.0 |
| `rapidocr` | 3.9.0 | 3.9.1 |
| `langchain` | 1.3.11 | 1.3.13 |
| `langchain-core` | 1.4.8 | 1.4.9 |
| `langchain-google-genai` | 4.2.6 | 4.2.7 |
| `langchain-mistralai` | 1.1.5 | 1.1.6 |
| `langchain-openai` | 1.3.3 | 1.3.5 |
| `langgraph` | 1.2.7 | 1.2.9 |
| `uvicorn` | 0.49.0 | 0.51.0 |
| `mypy` (dev) | 2.1.0 | 2.3.0 |
| `ruff` (dev) | 0.15.20 | 0.15.21 |
| `anyio` | 4.14.1 | 4.14.2 |
| `cffi` | 2.0.0 | 2.1.0 |
| `charset-normalizer` | 3.4.7 | 3.4.9 |
| `filelock` | 3.29.4 | 3.29.7 |
| `google-auth` | 2.55.1 | 2.56.0 |
| `google-genai` | 2.10.0 | 2.11.0 |
| `grpcio` | 1.81.1 | 1.82.1 |
| `huggingface-hub` | 1.21.0 | 1.23.0 |
| `kubernetes` | 36.0.2 | 36.0.3 |
| `numpy` | 2.5.0 | 2.5.1 |
| `openai` | 2.44.0 | 2.45.0 |
| `pyasn1` | 0.6.3 | 0.6.4 |
| `python-discovery` | 1.4.2 | 1.4.4 |
| `regex` | 2026.6.28 | 2026.7.10 |
| `tqdm` | 4.68.3 | 4.68.4 |
| `types-requests` (dev) | 2.33.0.20260518 | 2.33.0.20260712 |
| `typing-extensions` | 4.15.0 | 4.16.0 |
| `xxhash` | 3.8.0 | 3.8.1 |
| `librt` (transitive) | 0.12.0 | 0.13.0 |

`pyproject.toml` floors were left unchanged — every new locked version already satisfies the existing `>=` constraints, so no source edits were needed.

**Frontend** (`frontend/package-lock.json` only, via `npm -C frontend update` — `package.json` semver ranges unchanged, pure patch/minor lockfile refresh):

| Package | Before | After |
|---|---|---|
| `@typescript-eslint/eslint-plugin` | 8.62.1 | 8.64.0 |
| `@typescript-eslint/parser` | 8.62.1 | 8.64.0 |
| `eslint` | 10.6.0 | 10.7.0 |
| `vite` | 8.1.2 | 8.1.4 |
| `vitest` | 4.1.9 | 4.1.10 |
| assorted transitive patch bumps | — | — |

### Not applied / deferred

- **`setuptools` 81.0.0 → 83.0.0`: fix exists for a flagged pip-audit finding (`PYSEC-2026-3447`) but `uv lock --upgrade-package setuptools` proved it is transitively pinned by `torch==2.12.1` (`setuptools<82`). Forcing it would require also bumping `torch` (heavy CUDA/ML dependency, itself only a minor bump to 2.13.0 but with a large blast radius for an OCR/embedding pipeline) — treated as out of scope for a build-tool-only CVE this cycle. Risk assessment: `setuptools` here is only a build-backend requirement (`[build-system] requires = ["setuptools>=61.0"]`) resolved from a trusted, pinned lockfile; it is not exposed to untrusted/attacker-controlled package metadata at runtime, so the practical exploitability in this deployment is low. Flagged for the next cycle to revisit alongside a deliberate `torch` bump.

### Security findings

- **`npm -C frontend audit`: 0 vulnerabilities.**
- **Python (`pip-audit` against exported `uv.lock` reqs, resolved with the project's own Python 3.12 interpreter via `uv run --with pip-audit`): 2 findings.**
  - **CRITICAL — still un-applied, no fix exists yet:** `chromadb` **1.5.9** (current latest release on PyPI) — **PYSEC-2026-311 / CVE-2026-45829 / GHSA-f4j7-r4q5-qw2c ("ChromaToast")**, a pre-authentication RCE in the `/api/v2/tenants/{tenant}/databases/{db}/collections` endpoint via a malicious embedding-function model reference with `trust_remote_code=true`. This is the same finding documented in the 2026-07-08 log (PR #57) — re-verified this cycle via `pip index versions chromadb`: still no patched release on PyPI.
    - **Risk assessment (unchanged):** this app only ever constructs `langchain_chroma.Chroma(...)` as an embedded/persistent client (`ingestion.py`, `graph/`) — it never starts chromadb's standalone HTTP server (`chroma run` / `HttpClient`) and never sets `trust_remote_code`. The vulnerable server endpoint is not exposed by this deployment. Vulnerable code still ships in the dependency; tracked for a future cycle, weekly-audit.yml will keep re-checking automatically.
  - **`setuptools` 81.0.0 — `PYSEC-2026-3447`, fix at 83.0.0** — see "Not applied / deferred" above for why this was not force-applied this cycle.

### Compatibility check (post-change verification, all green)
- `uv run pytest tests/ -v` → 177 passed (no change from baseline)
- `uv run ruff check .`, `uv run black --check .`, `uv run isort --check .` → all clean
- `uv run pre-commit run --all-files` (black, isort hooks) → Passed
- `npm -C frontend run test` → 29 passed, `npm -C frontend run lint` and `npm -C frontend run build` → clean

### Known pre-existing issue (not introduced this cycle)
- `uv run mypy api/main.py api/rate_limit.py tests/test_api.py` reports **40 errors in 18 files**. Verified by temporarily reverting `uv.lock` to the untouched `staging` baseline and re-running with the original `mypy==2.1.0` — the identical 40 errors are already present before any dependency change this cycle made. Mostly `langchain`/`langgraph` `Runnable`/`BaseChatModel` typing mismatches (`graph/chains/*`, `graph/nodes/*`, `graph/graph.py`) plus a couple of unrelated `attr-defined`/`assignment` issues (`ingestion.py`, `document_updates.py`, `build_document_sources.py`, `api/rate_limit.py`). Not caused by this cycle's bumps and not fixed here (would require a dedicated typing pass, out of scope for a weekly dependency/security cycle) — flagged for a future cycle.

### Major upgrades pending (not applied — flagged for manual review)

| Package | Current | Available | Why held back |
|---|---|---|---|
| `chromadb` | 1.5.9 | — (unpatched) | See security findings above |
| `setuptools` | 81.0.0 | 83.0.0 | Security fix exists but pinned `<82` transitively by `torch==2.12.1`; would require a coordinated `torch` bump |
| `typescript` (frontend, dev) | 6.0.3 | 7.0.2 | Major — TS7 ("Corsa") is a from-scratch native/Go compiler port, needs dedicated review |
| `jsdom` (frontend, dev) | 28.1.0 | 29.1.1 | Major |
| `globals` (frontend, dev) | 16.5.0 | 17.7.0 | Major, carried over from the 2026-06-17 cycle |
| `eslint-plugin-react-refresh` (frontend, dev) | 0.4.26 | 0.5.3 | Pre-1.0 (`0.x`) bump outside current caret range — treated as breaking-risk per semver convention for `0.x` packages |
| `semchunk` | 3.2.5 | 4.1.1 | Major, transitive via `docling` |
| `opencv-python` | 4.13.0.92 | 5.0.0.93 | Major, transitive via `docling`/`rapidocr` — explicitly avoided (the known blanket-upgrade trap from the 2026-07-08 cycle) |
| `websockets` | 15.0.1 | 16.1 | Major, transitive |
| `torch` / `torchvision` | 2.12.1 / 0.27.1 | 2.13.0 / 0.28.0 | Minor, but heavy CUDA/ML dependency pair with a large blast radius (also the blocker for the `setuptools` security fix above) — deferred to a dedicated cycle |
| `transformers` | 5.8.1 | 5.14.0 | Large minor jump (6 releases), tied to `docling`/`torch` compatibility — deferred pending dedicated review |

### Not touched
PR #57 (2026-07-08 maintenance) and PR #58 (docs) — both open against `staging`, left completely untouched per instructions. PR #56 (`staging` → `master`) also untouched.
## 2026-07-08

### Checks performed
- Established baseline: `uv sync --all-extras`, `uv run pytest tests/ -v` (177 passed), `uv run ruff check .`, `uv run black --check .`, `uv run isort --check .`, `uv run mypy api/main.py api/rate_limit.py tests/test_api.py`, `uv run pre-commit run --all-files` — all green before and after changes
- `npm -C frontend ci`, `npm -C frontend run test` (29 passed), `npm -C frontend run lint`, `npm -C frontend run build` — all green before and after changes
- Python dependency audit: `uv export --format requirements-txt --no-hashes` + `pip-audit` (run in environment-scan mode against the synced `.venv`, since resolving the exported requirements file against the live PyPI index failed — this repo's lockfile already contains newer point releases than are currently published upstream, e.g. `numpy==2.5.0`)
- `uv pip list --outdated` to check newer versions of all resolved packages, direct and transitive
- Frontend: `npm -C frontend outdated`, `npm -C frontend audit`
- Reviewed `.github/workflows/ci.yml` for Node/Python version drift against `pyproject.toml`, `.python-version`, and `frontend/package.json`/`vite` engine requirements
- Reviewed `Dockerfile` and `frontend/Dockerfile` for version drift against the CI toolchain
- Verified `.github/dependabot.yml` and `.github/workflows/weekly-audit.yml` (added in a prior cycle, PR #43) are present and match the intended spec: dependabot covers npm (`/frontend`), pip (`/`), and github-actions (`/`) ecosystems, weekly, targeting `staging`; the weekly-audit workflow runs `pip-audit` (via `uv export`) and `npm audit` and opens/updates a `security-audit`-labelled issue on findings. No changes needed — this repo already has parity with `eikrad/Job-Tracker`.

### Fixes applied

- **Docker Node version drift** — `frontend/Dockerfile` was still pinned to `node:20-alpine`, while CI (`.github/workflows/ci.yml`) has used Node 22 since the 2026-06-10 cycle and Vite 8 targets `20.19+ or 22.12+`. Bumped to `node:22-alpine` so the container build stage matches the tested CI environment. (Docker daemon unavailable in this sandbox so the image itself could not be built end-to-end; the underlying `npm ci && npm run build` steps were verified separately on Node 22.)
- **Python dependency bumps** (patch/minor, no major version changes) — updated `pyproject.toml` lower bounds and re-locked `uv.lock`:
  - `docling` `>=2.101.0` → `>=2.111.0`
  - `langchain-google-genai` `>=4.2.0` → `>=4.2.7`
  - `langchain-mistralai` `>=1.1.0` → `>=1.1.6`
  - `langgraph` `>=1.2.0` → `>=1.2.8`
  - `uvicorn[standard]` `>=0.49.0` → `>=0.51.0`
  - `mypy` (dev) `>=2.1.0` → `>=2.2.0`

  Full test/lint suite re-verified green after each change. Deliberately used `uv lock --upgrade-package` per-package rather than a blanket `uv lock --upgrade`, because the latter also pulled `opencv-python` 4.13.0.92 → 5.0.0.93 (a major bump, transitive via `docling`/`rapidocr`) — left untouched, see below.
- **Frontend dependency bumps** (patch, within existing `package.json` semver ranges) — `npm -C frontend update`: `@typescript-eslint/eslint-plugin` / `@typescript-eslint/parser` `8.62.1` → `8.63.0`, `vite` `8.1.2` → `8.1.3`, `vitest` `4.1.9` → `4.1.10` (and assorted transitive patch bumps). `package.json` ranges (`^8.60.0`, `^8.0.0`, `^4.1.7`) unchanged; only `package-lock.json` updated.

### Security findings

- **CRITICAL — CVE-2026-45829 / GHSA-f4j7-r4q5-qw2c / PYSEC-2026-311 (ChromaDB "ChromaToast")** — pre-authentication remote code execution in `chromadb`'s `/api/v2/tenants/{tenant}/databases/{db}/collections` endpoint via a malicious embedding-function model reference with `trust_remote_code=true`. CVSS ~9.3–10. Affects all `chromadb` 1.0.0–1.5.9 (the current latest release on PyPI as of this cycle — **no patched version exists yet**, confirmed via `pip index versions chromadb` and the GitHub advisory). Flagged, not silently applied, because there is no safe version bump available at all (not even a major one).
  - **Risk assessment for this repo**: exposure appears low in practice. `ingestion.py` and `graph/` only ever construct `langchain_chroma.Chroma(...)` as an embedded/persistent client; the codebase never starts `chromadb`'s standalone HTTP server (`chroma run` / `chromadb.HttpClient`), and no application code sets `trust_remote_code=True` anywhere. The vulnerable `/api/v2/.../collections` server endpoint is therefore not exposed by this deployment as it stands today.
  - **Action**: no code change made. Recommend tracking upstream for a patched `chromadb` release and re-running `pip-audit` weekly (now automated via `weekly-audit.yml`); if `chromadb` is ever run as a standalone server or exposed over the network in the future, apply the documented interim mitigation (disable `trust_remote_code` server-side, restrict network access to the Chroma port) before doing so.
- `npm -C frontend audit`: 0 vulnerabilities found.

### Dependency status

**Python backend (`pyproject.toml`):**

| Package | Constraint | Status |
|---|---|---|
| `chromadb` | `>=1.5.0` | Current (1.5.9, latest on PyPI) — see security findings above |
| `fastapi` | `>=0.136.0` | Current (resolves to 0.139.0) |
| `langchain` | `>=1.3.0` | Current (resolves to 1.3.11) |
| `langgraph` | `>=1.2.8` | Updated this cycle |
| `docling` | `>=2.111.0` | Updated this cycle |
| `langchain-google-genai` | `>=4.2.7` | Updated this cycle |
| `langchain-mistralai` | `>=1.1.6` | Updated this cycle |
| `uvicorn` | `>=0.51.0` | Updated this cycle |
| `redis` | `>=8.0.0` | Current (resolves to 8.0.1) |
| `mypy` (dev) | `>=2.2.0` | Updated this cycle |

**Frontend (`frontend/package.json`):**

| Package | Constraint | Status |
|---|---|---|
| `react` | `^19.2.5` | Current |
| `react-markdown` | `^10.1.0` | Current |
| `vite` | `^8.0.0` | Current (resolves to 8.1.3, updated this cycle) |
| `typescript` | `~6.0.0` | Current within range — TypeScript 7 available, see below |
| `eslint` | `^10.0.0` | Current |
| `vitest` | `^4.1.7` | Current (resolves to 4.1.10, updated this cycle) |
| `@vitejs/plugin-react` | `^6.0.0` | Current |
| `globals` | `^16.5.0` | Upgrade candidate carried over from 2026-06-17 — see below |

### Major upgrades pending (manual review required)

| Package | Current | Available | Why not applied automatically |
|---|---|---|---|
| `chromadb` (Python) | `1.5.9` | — (no fix yet) | CRITICAL unpatched CVE-2026-45829; not a version-bump fix, tracked in Security findings above. No action possible until upstream ships a patch. |
| `typescript` (frontend) | `~6.0.0` (6.0.3) | `7.0.2` | Major version bump. TypeScript 7 ("Corsa") is a from-scratch native/Go-based compiler port with tooling and plugin-ecosystem implications — needs a dedicated review/testing cycle, not a drive-by bump. |
| `jsdom` (frontend, dev) | `^28.0.0` (28.1.0) | `29.1.1` | Major version bump; used only in the Vitest test environment but warrants its own verification pass. |
| `globals` (frontend, dev) | `^16.5.0` (16.5.0) | `17.7.0` | Major version bump, carried over from the 2026-06-17 cycle. ESLint 10 is compatible with both; still not applied without explicit review. |
| `eslint-plugin-react-refresh` (frontend, dev) | `^0.4.24` (0.4.26) | `0.5.3` | Pre-1.0 package — a `0.4` → `0.5` bump is outside the current caret range and can carry breaking changes under semver convention for `0.x` packages; requires a deliberate `package.json` range change rather than an automatic update. |

---

## 2026-06-17

### Checks performed
- Reviewed all CI workflows — all passing (last successful run: 2026-06-17T09:29:27Z on master)
- Reviewed `pyproject.toml` Python backend dependency bounds
- Reviewed `frontend/package.json` frontend dependencies
- Compared versions cross-repo against bandsearch-app

### Fixes applied
No fixes needed this cycle.

### Dependency status

**Python backend (`pyproject.toml`):**
Bounds updated as part of v0.4.0 (2026-06-11). All constraints reflect currently installed stable versions resolved by `uv.lock`.

| Package | Constraint | Status |
|---|---|---|
| `fastapi` | `>=0.136.0` | Current |
| `langchain` | `>=1.3.0` | Current |
| `langgraph` | `>=1.2.0` | Current |
| `chromadb` | `>=1.5.0` | Current |
| `uvicorn` | `>=0.49.0` | Current |
| `langchain-google-genai` | `>=4.2.0` | Current |
| `langchain-openai` | `>=1.3.0` | Current |
| `langchain-mistralai` | `>=1.1.0` | Current |
| `redis` | `>=8.0.0` | Current |
| `docling` | `>=2.101.0` | Current |

**Frontend (`frontend/package.json`):**

| Package | Constraint | Status |
|---|---|---|
| `react` | `^19.2.5` | Current |
| `react-markdown` | `^10.1.0` | Current |
| `vite` | `^8.0.0` | Current |
| `typescript` | `~6.0.0` | Current |
| `eslint` | `^10.0.0` | Current |
| `vitest` | `^4.1.7` | Current |
| `@vitejs/plugin-react` | `^6.0.0` | Current |
| `globals` | `^16.5.0` | Upgrade candidate (see below) |

### Upgrade candidates

| Package | In use | Available | Notes |
|---|---|---|---|
| `globals` (frontend) | `^16.5.0` | `^17.x` | ESLint 10 is compatible with both 16 and 17 — not blocking. bandsearch-app already on `^17.6.0`. Upgrade requires a `package-lock.json` refresh (`npm update globals`). |

---

## 2026-06-10

### Checks performed
- Reviewed all dependencies in `pyproject.toml` and `frontend/package.json`
- Reviewed CI workflow in `.github/workflows/ci.yml`
- Compared versions against current ecosystem state

### Fixes applied

- **CI Node version** — Bumped Node from `20` to `22` (LTS) in `.github/workflows/ci.yml`. Vite 8 officially targets Node 20.18+ or 22+; using the LTS release explicitly removes any ambiguity and aligns with the Node.js long-term support schedule.

### Dependency status

**Python backend (`pyproject.toml`):**
All deps use `>=` lower bounds and are resolved/pinned by `uv.lock`. No updates needed this cycle.

| Package | Constraint | Status |
|---|---|---|
| `fastapi` | `>=0.115.0` | Current |
| `langchain` | `>=1.2.7` | Current |
| `langgraph` | `>=1.0.7` | Current |
| `chromadb` | `>=1.4.1` | Current |
| `uvicorn` | `>=0.32.0` | Current |
| `langchain-google-genai` | `>=4.0.0` | Current |
| `langchain-openai` | `>=0.3.0` | Current |
| `langchain-mistralai` | `>=0.1.0` | Current |
| `redis` | `>=5.0.0` | Current |
| `docling` | `>=2.0.0` | Current |

**Frontend (`frontend/package.json`):**
All major deps already on latest major versions.

| Package | Constraint | Status |
|---|---|---|
| `react` | `^19.2.5` | Current |
| `react-markdown` | `^10.1.0` | Current |
| `vite` | `^8.0.0` | Current |
| `typescript` | `~6.0.0` | Current |
| `eslint` | `^10.0.0` | Current |
| `vitest` | `^4.1.7` | Current |
| `@vitejs/plugin-react` | `^6.0.0` | Current |

### No major upgrades pending
All packages are on current major versions this cycle.
