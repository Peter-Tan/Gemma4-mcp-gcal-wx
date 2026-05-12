# Register Windows Task Scheduler job for nightly outfit recommendation
# Run this script once as Administrator

$pythonExe = "C:\vscode\nlp\Gemma4\.venv\Scripts\python.exe"
$workDir   = "C:\vscode\nlp\MCP\gemma_outfit"

$action = New-ScheduledTaskAction `
    -Execute $pythonExe `
    -Argument "-m outfit_agent.run_outfit" `
    -WorkingDirectory $workDir

$trigger = New-ScheduledTaskTrigger -Daily -At 22:00

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable:$false `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName "GemmaOutfitNightly" `
    -Action $action -Trigger $trigger -Settings $settings `
    -Description "Gemma 4 E4B daily outfit recommendation at 22:00"

Write-Host "Task 'GemmaOutfitNightly' registered. Trigger: daily 22:00."

