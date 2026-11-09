@echo off
setlocal
docker compose -f docker-compose.agent.yml --profile polling up --build bot-polling
if errorlevel 1 exit /b %errorlevel%
