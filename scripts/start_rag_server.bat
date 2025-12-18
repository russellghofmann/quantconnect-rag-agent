@echo off
echo Activating Python virtual environment...
call .venv\Scripts\activate.bat

echo Starting RAG API server...
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

pause