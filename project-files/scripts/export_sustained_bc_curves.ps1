param(
  [string]$Root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path,
  [string]$Output = (Join-Path (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path 'results/sustained-bc-locked-test-63006617'),
  [int]$EvalFrequency = 50000,
  [int]$TrainingTimesteps = 5120000
)
$ErrorActionPreference = 'Stop'
$metrics = @('eval/success_rate','train/bc_coef','train/actor_lr_scale','train/bc_mse','train/explained_variance','train/approx_kl')
$all = [System.Collections.Generic.List[object]]::new()
foreach ($seed in 0..2) {
  foreach ($arm in @('decay','sustained')) {
    $job = if ($arm -eq 'decay') { '62909317' } else { '63006616' }
    $log = Join-Path $Root ("ppo-both-yaw-$job`_$seed.out")
    if ($arm -eq 'sustained') { $log = Join-Path $Root ("ppo-sustained-bc-63006616_$seed.out") }
    $content = Get-Content -Raw -LiteralPath $log
    $blocks = [regex]::Split($content, '(?m)^-{10,}\s*$')
    $rows = foreach ($block in $blocks) {
      $map = @{}
      foreach ($line in ($block -split "`r?`n")) {
        if ($line -match '^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*$') {
          $key = $Matches[1].Trim(); $value = $Matches[2].Trim()
          if ($key -and $value -and $value -match '^[-+0-9.eE]+$') { $map[$key] = [double]::Parse($value,[Globalization.CultureInfo]::InvariantCulture) }
        }
      }
      if ($map.Count) { $map }
    }
    $evaluationIndex = 0
    for ($i=0; $i -lt $rows.Count; $i++) {
      $r = $rows[$i]
      if (!$r.ContainsKey('success_rate') -or !$r.ContainsKey('episodes')) { continue }
      $evaluationIndex++
      # The callback runs at eval_freq absolute environment steps. Stdout's next
      # rollout table is not the evaluation timestamp (and can be one rollout later).
      $scheduledCount = [int][Math]::Floor($TrainingTimesteps / $EvalFrequency)
      if ($evaluationIndex -le $scheduledCount) { $step = $evaluationIndex * $EvalFrequency }
      else { $step = $TrainingTimesteps }
      $rec = [ordered]@{arm=$arm;seed=$seed;steps=$step}
      foreach ($m in $metrics) {
        $key = ($m -split '/')[-1]
        $rec[$key] = if ($r.ContainsKey($key)) { $r[$key] } else { [double]::NaN }
      }
      $all.Add([pscustomobject]$rec)
    }
    $expectedEvaluations = [int][Math]::Floor($TrainingTimesteps / $EvalFrequency) + 1
    if ($evaluationIndex -ne $expectedEvaluations) { throw "${arm} seed ${seed}: expected $expectedEvaluations eval tables, found $evaluationIndex" }
  }
}
New-Item -ItemType Directory -Force -Path $Output | Out-Null
$csv = Join-Path $Output 'training-curves.csv'
$all | Sort-Object arm,seed,steps | Export-Csv -NoTypeInformation -Encoding utf8 -LiteralPath $csv
"Extracted $($all.Count) evaluation records to $csv"
foreach ($row in $all | Group-Object arm,seed | Sort-Object Name) { "{0}: n={1}, range={2}..{3}" -f $row.Name,$row.Count,($row.Group.steps | Measure-Object -Minimum).Minimum,($row.Group.steps | Measure-Object -Maximum).Maximum }
$specs = @(
  @{key='success_rate';label='Development success rate';min=0.0;max=1.0},
  @{key='bc_coef';label='BC coefficient';min=0.0;max=1.05},
  @{key='actor_lr_scale';label='Actor LR scale';min=0.0;max=1.05},
  @{key='bc_mse';label='BC MSE';min=0.0;max=0.10},
  @{key='explained_variance';label='Explained variance';min=-1.0;max=1.0},
  @{key='approx_kl';label='Approximate KL';min=0.0;max=0.10}
)
$palette = @('#0072B2','#D55E00','#009E73')
$svg = [System.Collections.Generic.List[string]]::new()
$svg.Add('<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="900" viewBox="0 0 1200 900">')
$svg.Add('<rect width="1200" height="900" fill="white"/><text x="600" y="28" text-anchor="middle" font-family="sans-serif" font-size="20">Sustained BC and decay PPO: full held-out development curves</text>')
for ($p=0; $p -lt $specs.Count; $p++) {
  $col=$p%2; $row=[Math]::Floor($p/2); $x0=70+$col*570; $y0=65+$row*270; $w=500; $h=190; $spec=$specs[$p]
  $svg.Add("<text x='$($x0+$w/2)' y='$($y0-12)' text-anchor='middle' font-family='sans-serif' font-size='15'>$($spec.label)</text>")
  $svg.Add("<path d='M $x0 $y0 L $x0 $($y0+$h) L $($x0+$w) $($y0+$h)' fill='none' stroke='#444'/>")
  foreach ($tick in 0..2) {
    $value=$spec.max-($spec.max-$spec.min)*$tick/2; $yy=$y0+$h*$tick/2
    $label=$value.ToString('0.00',[Globalization.CultureInfo]::InvariantCulture)
    $svg.Add("<line x1='$x0' y1='$yy' x2='$($x0+$w)' y2='$yy' stroke='#ddd' stroke-width='0.7'/><text x='$($x0-7)' y='$($yy+3)' text-anchor='end' font-family='sans-serif' font-size='9'>$label</text>")
  }
  foreach ($tick in 0..4) { $xx=$x0+$w*$tick/4; $stepLabel=($tick*1.28).ToString('0.00'); $svg.Add("<text x='$xx' y='$($y0+$h+17)' text-anchor='middle' font-family='sans-serif' font-size='10'>$stepLabel</text>") }
  $svg.Add("<text x='$($x0+$w/2)' y='$($y0+$h+34)' text-anchor='middle' font-family='sans-serif' font-size='10'>Environment steps (millions)</text>")
  foreach ($arm in @('decay','sustained')) { foreach ($seed in 0..2) {
    $pts = foreach ($d in ($all | Where-Object {$_.arm -eq $arm -and $_.seed -eq $seed} | Sort-Object steps)) {
      $v=[double]$d.PSObject.Properties[$spec.key].Value; if ([double]::IsNaN($v)) { continue }; $xx=$x0+$w*[double]$d.steps/5120000; $yy=$y0+$h-($v-$spec.min)/($spec.max-$spec.min)*$h; '{0:0.0},{1:0.0}' -f $xx,$yy
    }
    $dash=if($arm -eq 'decay') {" stroke-dasharray='4 3'"} else {''}; $svg.Add("<polyline points='$($pts -join ' ')' fill='none' stroke='$($palette[$seed])' stroke-width='1.4'$dash opacity='0.85'/>")
  }}
}
for($seed=0;$seed -lt 3;$seed++){ $x=80+$seed*110; $svg.Add("<line x1='$x' y1='865' x2='$($x+24)' y2='865' stroke='$($palette[$seed])' stroke-width='2'/><text x='$($x+29)' y='869' font-family='sans-serif' font-size='11'>seed $seed</text>") }
$svg.Add("<line x1='430' y1='865' x2='454' y2='865' stroke='#444' stroke-width='2'/><text x='459' y='869' font-family='sans-serif' font-size='11'>sustained (solid)</text><line x1='610' y1='865' x2='634' y2='865' stroke='#444' stroke-width='2' stroke-dasharray='4 3'/><text x='639' y='869' font-family='sans-serif' font-size='11'>decay baseline (dashed)</text>")
$svg.Add('</svg>')
$svgPath=Join-Path $Output 'training-curves.svg'; [IO.File]::WriteAllLines($svgPath,$svg,[Text.UTF8Encoding]::new($false)); "Wrote plot $svgPath"
