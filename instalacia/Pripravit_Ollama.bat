@echo off
echo Ollama je VOLITELNA. Pre cloudovy Groq a FastEmbed ju nepotrebujes.
echo Stahujem lokalny chat model pre Ollama...
where ollama >nul 2>&1
if errorlevel 1 (
    echo Ollama nebola najdena. Nainstaluj ju z https://ollama.com/download
    pause
    exit /b 1
)
ollama pull qwen3:4b
if errorlevel 1 goto problem
echo Volitelne modely: ollama pull llama3.2:3b alebo ollama pull mxbai-embed-large
echo Hotovo.
pause
exit /b 0
:problem
echo Stahovanie zlyhalo. Skontroluj pripojenie a spustenie Ollama.
pause
