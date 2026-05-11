# Manual dry run — prints recommendation to console, no toast
$env:PYTHONPATH = "C:\vscode\nlp\MCP\gemma_outfit"

& "C:\vscode\nlp\Gemma4\.venv\Scripts\python.exe" -m outfit_agent.run_outfit --dry-run
