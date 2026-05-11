$win_sec = 1
$hop_sec = 1
$model_name = "clap"

$data_dir = "..\clotho-moment_generetor\clotho-moment"

Write-Host "Starting text feature extraction..."

# Loop through train valid test for text features
foreach ($mode in @("train", "valid", "test")) {
    Write-Host "--- Mode: $mode ---"
    python extract_text_feat.py `
    "$data_dir\text\$mode.jsonl" `
    "$data_dir\feature" `
    "--model_name=$model_name"

    if ($LASTEXITCODE -ne 0) {
        Write-Error "Error in text extraction for mode $mode. Exiting."
        exit 1
    }
}

Write-Host "Starting audio feature extraction..."

# Loop through train valid test for audio features
foreach ($mode in @("train", "valid", "test")) {
    Write-Host "--- Mode: $mode ---"
    python extract_audio_feat.py `
        "$data_dir\wav\$mode" `
        "$data_dir\feature" `
        "--win_sec" $win_sec `
        "--hop_sec" $hop_sec `
        "--model_name=$model_name"

    if ($LASTEXITCODE -ne 0) {
        Write-Error "Error in audio extraction for mode $mode. Exiting."
        exit 1
    }
}

Write-Host "All feature extraction tasks completed successfully."