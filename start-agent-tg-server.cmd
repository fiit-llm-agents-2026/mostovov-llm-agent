@echo off
setlocal
docker compose -f docker-compose.agent.yml --profile webhook up --build bot-webhook webhook-proxy
if errorlevel 1 exit /b %errorlevel%
