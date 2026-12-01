<#
.SYNOPSIS
Launch the Looped FOK OpenAI-compatible proxy on Windows 10/11.
#>
param(
    [string]$Upstream = "http://127.0.0.1:8189",
    [string]$Backend = "loom",
    [string]$Model = "inkling-stage-e",
    [string]$PublicModel = "inkling-fok-memory",
    [int]$Port = 8190,
    [string]$Store = "$env:LOCALAPPDATA\looped-fok\memories.db",
    [switch]$EnableSkills
)

$argsList = @(
    "-m", "looped_fok.cli", "serve",
    "--backend", $Backend,
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--upstream", $Upstream,
    "--model", $Model,
    "--public-model", $PublicModel,
    "--store", $Store,
    "--top-k", "8",
    "--write-top-k", "12",
    "--default-temperature", "1.0",
    "--default-top-p", "1.0"
)
if ($EnableSkills) {
    $argsList += "--enable-skills"
}

python @argsList
