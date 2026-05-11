# One-time interactive OAuth for Google Calendar
# A browser window will open for Google sign-in

$env:GOOGLE_OAUTH_CREDENTIALS = "C:\vscode\nlp\MCP\gemma_outfit\credentials\gcp_oauth.json"
$env:PYTHONPATH = "C:\vscode\nlp\MCP\gemma_outfit"

& "C:\vscode\nlp\Gemma4\.venv\Scripts\python.exe" -m mcp_servers.google_calendar.server --auth

Write-Host ""
Write-Host "OAuth complete. Token saved to credentials\gcal_token.json"
Write-Host "Headless runs will use this token automatically."
