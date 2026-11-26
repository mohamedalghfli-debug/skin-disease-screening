# Skin Disease Screening System

A Flask web application for preliminary visual screening of burns and selected skin conditions. It serves trained TensorFlow/Keras models and supports two inference strategies:

- Flat classification with InceptionV3
- Two-stage classification with a MobileNetV2 router and specialist InceptionV3 models

The supported results are first-, second-, and third-degree burns, dermatitis, eczema, and ringworm.

> This project is for research and preliminary screening only. It is not a medical device and its output is not a confirmed diagnosis.

## Requirements

- Python 3.12
- At least 2 GB of available memory for deployment

## Model files

Download the four `.keras` assets from the `v1.0.0` release in this repository. Create
`deployment_bundle/models/` in the project and place the files there with these names:

- `flat_best.keras`
- `stage1_binary.keras`
- `stage2_burn.keras`
- `stage2_skin.keras`

The separate top-level `models/` folder contains Python code for loading the trained models.

## Local setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python app.py
```

Open <http://127.0.0.1:5000>. The application creates its SQLite database and log directory automatically.

Before running in a shared or production environment, set a persistent `SECRET_KEY` in `.env` or in the host's environment settings.

## Production deployment

The included `Procfile` starts the application with Gunicorn:

```text
gunicorn --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:$PORT wsgi:app
```

Use one worker because each worker loads all four TensorFlow models into memory. Threads allow concurrent web requests while model inference remains protected by the application's prediction lock.

Use Python 3.12 on the host. Install `requirements.txt` and make the four model files available at
`deployment_bundle/models/` before starting Gunicorn. For a public repository, the following shell
commands can run as part of the build. Replace `OWNER/REPOSITORY` with the GitHub repository name.

```sh
set -e
python -m pip install -r requirements.txt
mkdir -p deployment_bundle/models
release_url=https://github.com/OWNER/REPOSITORY/releases/download/v1.0.0
for model in flat_best stage1_binary stage2_burn stage2_skin; do
  curl --fail --location --retry 3 --output "deployment_bundle/models/$model.keras" "$release_url/$model.keras"
done
```

For a private repository, supply the release assets to the build through authenticated access or
your host's private storage. Set a long random `SECRET_KEY` and set `ENABLE_HISTORY_PAGE=false`
for public deployments. If screening history must survive redeployment, set `DATABASE_PATH` to a
path on persistent storage. Verify readiness at `/health`.

## Configuration

| Variable | Default | Purpose |
|---|---:|---|
| `SECRET_KEY` | Random per start | Session signing key; always set this in production |
| `HOST` | `127.0.0.1` | Local development bind address |
| `PORT` | `5000` | Local port; deployment hosts normally provide this |
| `DATABASE_PATH` | `data/screening_logs.db` | SQLite database location |
| `LOG_PATH` | `logs/app.log` | Application log location |
| `ENABLE_HISTORY_PAGE` | `true` | Enables the shared screening-history page |
| `DEPLOYMENT_BUNDLE_DIR` | `deployment_bundle` | Runtime model bundle location |
| `OPENAI_API_KEY` | Empty | Enables the optional image check, explanations, and assistant |
| `OPENAI_FEATURES_ENABLED` | `true` | Master switch for optional API-backed features |

Optional API-backed features remain disabled when `OPENAI_API_KEY` is empty. The trained CNN models continue to perform classification locally.

## Project structure

```text
app.py                 Flask application factory and development entry point
wsgi.py                Production WSGI entry point
config.py              Environment-based configuration
deployment_bundle/     Runtime metadata, trained models, and evaluation assets
models/                 Custom TensorFlow layers
routes/                 Web and API routes
services/               Inference, storage, report, and assistant services
static/                 CSS, JavaScript, and images
templates/              Jinja templates
utils/                  Shared application errors and helpers
```

## Health check

`GET /health` returns model, metadata, and database readiness. A healthy deployment returns HTTP 200 with `"status": "ok"`.
