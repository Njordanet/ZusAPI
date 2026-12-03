# ZusAPI — Claude Instructions

> **Cross-Tool Continuity**: Check and update [/Users/nicholasjordan/Claude/CONTINUITY.md](file:///Users/nicholasjordan/Claude/CONTINUITY.md) on session start and milestone handoffs.

---

## 1. Architecture & Technology Stack

- **Framework**: Python 3.12, FastAPI, Uvicorn (ASGI).
- **Validation & Data Models**: Pydantic v2 schemas (`app/schemas/`).
- **Networking & Clients**: Asynchronous HTTP client via `httpx` with persistent connection pooling and robust timeout handling.
- **Client Schema Alignment**:
  - Pydantic response models must strictly mirror the Swift `Codable` structs in the `Zus` iOS client (`WeatherData`, `HourlyForecast`, `DailyForecast`, `AlertItem`, `LightningEvent`).
  - Maintain backward compatibility when introducing new fields (use optional types with default values).

---

## 2. Server Deployment (`panda`)

- **Host**: `panda` (`192.168.1.65` / `panda.local`).
- **Port**: `8000` (`http://192.168.1.65:8000`).
- **Deployment Script**:
  - Run `./scripts/deploy_panda.sh` to sync code and restart Docker Compose containers remotely:
    ```bash
    rsync -avz --exclude '__pycache__' --exclude '.git' ./ panda:~/zus-api/
    ssh panda "cd ~/zus-api && docker compose up -d --build"
    ```
- **Service Verification**:
  - Health check: `curl http://192.168.1.65:8000/api/v1/health`
  - Docs: `http://192.168.1.65:8000/docs`

---

## 3. Caching & Compute Efficiency

- **Spatial & Temporal Caching**: Prioritize TTL and spatial/bounding-box caching to prevent redundant upstream API fetches.
- **Compute Optimization**: Pre-filter coordinates before performing heavy trigonometric or spherical distance calculations.
- **Streaming & Memory**: Process large atmospheric grids in streaming chunks; never hold unnecessary model payloads in memory.

---

## 4. Git & Release Discipline

- **Push-to-Prod Only**: Do NOT commit or push to git unless specifically commanded for a production release.
- **Change Review & Semantic Versioning**: Before every production push, review all changes since the last release and update `VERSION` (`MAJOR.MINOR.PATCH`) according to scope and impact alongside `CHANGELOG.md` and annotated Git tags.

---

## 5. Strict Confidentiality

- **Proprietary Math & Internals**: Never publish or expose proprietary algorithms (such as `Diurnal Harmonic MOS`, `Multi-Horizon RLS`, `IDERW`, `RK2`, `Kuchera`, or internal vendor pipeline details) in public documentation, public release notes, or commit logs.
- **No Competitor References**: Avoid referencing competitor names in code comments or documentation.
