@echo off
echo ============================================
echo  Nexus Search AI - Local Startup
echo ============================================
echo.

where docker >nul 2>&1
if %ERRORLEVEL% neq 0 (
  echo ERROR: Docker is not installed. Install Docker Desktop first.
  exit /b 1
)

docker info >nul 2>&1
if %ERRORLEVEL% neq 0 (
  echo Starting Docker Desktop...
  start "" "C:\Program Files\Docker\Docker\Docker Desktop.exe"
  echo Waiting for Docker to be ready...
  timeout /t 30 /nobreak >nul
)

cd /d "%~dp0"
echo Starting backend services (Postgres, Redis, OpenSearch, Qdrant, Neo4j, API)...
docker compose up -d --build
if %ERRORLEVEL% neq 0 (
  echo.
  echo Docker build failed. Try: docker compose pull ^&^& docker compose up -d
  exit /b 1
)

echo Waiting for API to become healthy...
timeout /t 20 /nobreak >nul

echo Seeding sample articles...
docker compose exec -T backend python -m scripts.seed 2>nul

echo.
echo Backend: http://localhost:8000/docs
echo Starting frontend...
cd frontend
if not exist node_modules call npm install
start "Nexus Frontend" cmd /k npm run dev

echo.
echo ============================================
echo  App:        http://localhost:3000
echo  Playground: http://localhost:3000/playground
echo  API docs:   http://localhost:8000/docs
echo ============================================
echo No Anthropic/OpenAI key needed for search.
