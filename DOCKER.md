# Docker Usage

## Build

```powershell
docker build -t storyledger:latest .
```

## Run dashboard

```powershell
docker run --rm -it `
  --name storyledger `
  -p 27788:27788 `
  --env-file .env `
  -v "${PWD}/config.yaml:/app/config.yaml:ro" `
  -v "${PWD}/story_storage:/app/story_storage:ro" `
  -v "${PWD}/.progress:/app/.progress" `
  -v "${PWD}/output:/app/output" `
  -v "${PWD}/logs:/app/logs" `
  storyledger:latest
```

Open:

```text
http://localhost:27788
```

## Run pipeline

```powershell
docker run --rm -it `
  --env-file .env `
  -v "${PWD}/config.yaml:/app/config.yaml:ro" `
  -v "${PWD}/story_storage:/app/story_storage:ro" `
  -v "${PWD}/.progress:/app/.progress" `
  -v "${PWD}/output:/app/output" `
  -v "${PWD}/logs:/app/logs" `
  storyledger:latest `
  python main.py
```

With an explicit input file:

```powershell
docker run --rm -it `
  --env-file .env `
  -v "${PWD}/config.yaml:/app/config.yaml:ro" `
  -v "${PWD}/story_storage:/app/story_storage:ro" `
  -v "${PWD}/.progress:/app/.progress" `
  -v "${PWD}/output:/app/output" `
  -v "${PWD}/logs:/app/logs" `
  storyledger:latest `
  python main.py --input story_storage/your_novel.txt
```

## Compose

Start the dashboard:

```powershell
docker compose up --build
```

Run the pipeline with the compose service definition:

```powershell
docker compose run --rm storyledger python main.py
```

Stop the dashboard:

```powershell
docker compose down
```
