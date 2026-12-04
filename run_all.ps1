param(
    [ValidateSet("CESNET-TLS22", "CESNET-QUIC22")]
    [string]$Dataset = "CESNET-TLS22",
    [ValidateSet("XS", "S", "M", "L")]
    [string]$Size = "XS",
    [int]$Samples = 200000,
    [string]$PositiveSweep = "",
    [string]$Seeds = "42,43,44,45,46",
    [string]$TrainSizes = "5000,10000,20000,50000,100000",
    [string]$CalendarGroup = "date",
    [int]$FullModelsSize = 20000,
    [string]$CurveModels = "rf,gb",
    [string]$Models = "rf,gb,svm,knn,mlp,lr,dt",
    [int]$Jobs = 1
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Create .venv and install requirements-dev.txt before running this pipeline."
}
if ($Samples -lt 1 -or $Jobs -lt 1) {
    throw "Samples and Jobs must be positive."
}

$DatasetSlug = $Dataset.ToLowerInvariant()
$PerDate = $Dataset -eq "CESNET-TLS22"
$PositiveSweep = if ($PositiveSweep) {
    $PositiveSweep
} elseif ($Dataset -eq "CESNET-TLS22") {
    # Two article tasks plus two extra services for the "small volume" remark.
    "google-www,office-365,microsoft-update,seznam-media"
} else {
    "google-www,google-services"
}
$PerDateSuffix = if ($PerDate) { "_perdate" } else { "" }
$DataFile = Join-Path $PSScriptRoot "data\${DatasetSlug}_$($Size.ToLowerInvariant())_n${Samples}_seed42${PerDateSuffix}.parquet"
$OutSuffix = if ($CalendarGroup -eq "week") { "_week" } else { "" }
$MainOut = Join-Path $PSScriptRoot "results\run_$DatasetSlug$OutSuffix"
$TrialOut = Join-Path $PSScriptRoot "results\trial_$DatasetSlug$OutSuffix"
$TablesOut = Join-Path $PSScriptRoot "FINAL_GENERATED"
$DataDirectory = Split-Path $DataFile -Parent
New-Item -ItemType Directory -Force -Path $DataDirectory | Out-Null

# --max-train must not silently cap the largest requested training size.
$MaxTrain = ($TrainSizes -split "," | ForEach-Object { [int]$_.Trim() } | Measure-Object -Maximum).Maximum

$PrepareArgs = @(
    "prepare_cesnet.py", "--dataset", $Dataset, "--size", $Size,
    "--samples", $Samples, "--seed", "42", "--out", $DataFile
)
if ($PerDate) { $PrepareArgs += "--per-date" }
& $Python @PrepareArgs
if ($LASTEXITCODE -ne 0) { throw "CESNET preparation failed with exit code $LASTEXITCODE" }

& $Python "compare_models.py" --data $DataFile --positive-sweep $PositiveSweep `
    --windows 10 --main-window 10 --max-wait-ms 500 --c-fp 20 --c-fn 1 `
    --train-sizes 5000 --seeds 42 --models rf --bootstrap 50 --jobs 1 `
    --out $TrialOut --resume
if ($LASTEXITCODE -ne 0) { throw "Trial run failed with exit code $LASTEXITCODE" }

# The full model grid is kept only at $FullModelsSize (article table 2); at every other
# training size only $CurveModels run, which is what the learning curve needs.
& $Python "compare_models.py" --data $DataFile --positive-sweep $PositiveSweep `
    --windows 5,10,20,30 --main-window 10 --aux-train-sizes $FullModelsSize `
    --full-models-size $FullModelsSize --curve-models $CurveModels `
    --max-wait-ms 500 --c-fp 20 --c-fn 1 `
    --train-sizes $TrainSizes --seeds $Seeds --models $Models --max-train $MaxTrain `
    --calendar-group $CalendarGroup `
    --bootstrap 500 --jobs $Jobs --out $MainOut --resume
if ($LASTEXITCODE -ne 0) { throw "Main run failed with exit code $LASTEXITCODE" }

& $Python "aggregate_seeds.py" $MainOut --out (Join-Path $MainOut "seed_summary.csv")
if ($LASTEXITCODE -ne 0) { throw "Seed aggregation failed with exit code $LASTEXITCODE" }
& $Python "make_tables.py" $MainOut --out $TablesOut
if ($LASTEXITCODE -ne 0) { throw "Article table generation failed with exit code $LASTEXITCODE" }

$ServiceArgs = @()
foreach ($Service in ($PositiveSweep -split ",")) {
    if ($Service.Trim()) { $ServiceArgs += @("--service", $Service.Trim()) }
}
& $Python "rebuild_from_probabilities.py" $MainOut --out (Join-Path $MainOut "rebuilt") @ServiceArgs
if ($LASTEXITCODE -ne 0) { throw "Probability rebuild failed with exit code $LASTEXITCODE" }

Write-Host "Pipeline completed. Main results: $MainOut"
Write-Host "Article tables and figures: $TablesOut"
Write-Host "Rebuilt-from-probabilities tables: $(Join-Path $MainOut 'rebuilt')"
