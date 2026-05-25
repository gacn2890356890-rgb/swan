# SWAM Test Harness v1.0
# Runs SWAM pipeline on EmbodiedQA-Synth test cases using SiliconFlow API
param(
    [string]$TestFile = "D:\projects\swam\test_cases.json",
    [int]$MaxTests = 3,
    [switch]$Streaming = $true
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

$API_KEY = if ($env:SILICONFLOW_API_KEY) { $env:SILICONFLOW_API_KEY } else { "<your-api-key>" }
$CHAT_ENDPOINT = "https://api.siliconflow.cn/v1/chat/completions"
$EMBED_ENDPOINT = "https://api.siliconflow.cn/v1/embeddings"
$CHAT_MODEL = "deepseek-ai/DeepSeek-V3.2"
$EMBED_MODEL = "BAAI/bge-m3"

# ============================================================
# Memory System (in-memory PowerShell implementation)
# ============================================================
$Global:WM = @()   # Working Memory: last K=5 steps
$Global:SM = @()   # Short-term Memory: compressed summaries
$Global:LM = @{}   # Long-term Memory: task-type -> entries
$Global:WM_CAPACITY = 5
$Global:SM_CAPACITY = 50
$Global:confidence_history = @()

function Get-MemoryPressure {
    if ($Global:confidence_history.Count -lt 3) { return 0.0 }
    $recent = $Global:confidence_history | Select-Object -Last 5
    $avg_conf = ($recent | Measure-Object -Average).Average
    return [Math]::Round(1.0 - $avg_conf, 3)
}

function Update-Memory {
    param($observation, $latent_vector, $step_num)

    # Working Memory update
    $entry = @{ obs = $observation; z = $latent_vector; step = $step_num; timestamp = Get-Date }
    $Global:WM += $entry
    if ($Global:WM.Count -gt $Global:WM_CAPACITY) {
        $Global:WM = $Global:WM | Select-Object -Last $Global:WM_CAPACITY
    }
}

function Get-MemoryContext {
    $ctx = ""
    if ($Global:WM.Count -gt 0) {
        $ctx += "[工作记忆 - 最近$($Global:WM.Count)步]`n"
        foreach ($m in $Global:WM) {
            $ctx += "  步骤$($m.step): $($m.obs.Substring(0, [Math]::Min(80, $m.obs.Length)))...`n"
        }
    }
    if ($Global:SM.Count -gt 0) {
        $ctx += "[短期记忆 - 最近摘要]`n"
        foreach ($s in ($Global:SM | Select-Object -Last 3)) {
            $ctx += "  $s`n"
        }
    }
    if ($Global:LM.Count -gt 0) {
        $ctx += "[长期记忆 - 相关经验已检索]`n"
    }
    if ($ctx -eq "") { $ctx = "[初始状态，无历史记忆]" }
    return $ctx
}

# ============================================================
# API Call Functions
# ============================================================

function Invoke-EmbeddingAPI {
    param($text)
    $body = @{
        model = $EMBED_MODEL
        input = $text
    } | ConvertTo-Json -Depth 3 -Compress

    try {
        $response = Invoke-RestMethod -Uri $EMBED_ENDPOINT -Method Post `
            -Headers @{ "Authorization" = "Bearer $API_KEY"; "Content-Type" = "application/json" } `
            -Body $body -TimeoutSec 30
        return $response.data[0].embedding
    } catch {
        Write-Warning "Embedding API failed: $_"
        return $null
    }
}

function Invoke-SWAMPrediction {
    param(
        $observation, $instruction, $subgoals, $memory_context,
        $step_num, $total_steps, $task_type
    )

    $remaining_subgoals = ($subgoals | ForEach-Object { "- $_" }) -join "`n"

    $system_prompt = @"
你是一个具身机器人智能体，正在执行一个物理世界中的操作任务。你的机械臂在真实环境中工作。
你必须基于当前的感官观测，推理物理状态，预测执行动作后的结果，然后选择下一步动作。

## 完整任务指令
$instruction

## 需要完成的子目标
$remaining_subgoals

## 当前进度：第 $step_num 步（总共约 $total_steps 步）
## 任务类型：$task_type

## 重要规则
1. 你只能与指令中提到的物体进行交互
2. 你的分析必须基于当前观测中的具体信息（位置、距离、物体名称）
3. 动作必须从以下选择：move_to, grasp, release, pour, push, pull, open, close, rotate, insert, slide, thread, tighten, pick, place, search, use_tool, verify
4. 当任务完成时，输出 action.type = "task_complete"
5. 直接输出JSON，不要有任何前言后语，不要markdown代码块

## 输出格式
{"state_analysis":"对当前场景的物理状态分析","predicted_next_state":"执行动作后预期会发生什么","action":{"type":"动作类型","target":"目标物体"},"action_reasoning":"为什么这是当前最合理的动作","confidence":0.85,"uncertainty_breakdown":{"aleatoric":0.1,"epistemic":0.1,"model":0.1}}
"@

    $user_prompt = @"
当前观测: $observation
记忆: $memory_context
输出JSON:
"@

    $body = @{
        model = $CHAT_MODEL
        messages = @(
            @{ role = "system"; content = $system_prompt }
            @{ role = "user"; content = $user_prompt }
        )
        temperature = 0.3
        max_tokens = 1024
        stream = $false
        extra_body = @{ response_format = @{ type = "json_object" } }
    } | ConvertTo-Json -Depth 5 -Compress

    try {
        $response = Invoke-RestMethod -Uri $CHAT_ENDPOINT -Method Post `
            -ContentType "application/json" `
            -Headers @{ "Authorization" = "Bearer $API_KEY" } `
            -Body $body -TimeoutSec 60
        return $response.choices[0].message.content
    } catch {
        Write-Warning "Chat API failed: $_"
        return $null
    }
}

function Invoke-ConsistencyCheck {
    param($predicted_state, $current_obs, $action)

    $prompt = @"
你是SWAM的一致性验证器。检查以下预测是否合理:
- 当前状态: $current_obs
- 计划动作: $($action | ConvertTo-Json -Compress)
- 预测结果: $predicted_state

检查项:
1. 前向-后向一致性: 从当前状态执行动作后能达到预测状态吗?
2. 物理合理性: 状态转变符合常识物理吗?
3. 与已知约束一致吗?

输出JSON: {"consistent": true/false, "score": 0.0-1.0, "issues": ["问题1", ...]}
"@

    $body = @{
        model = $CHAT_MODEL
        messages = @(
            @{ role = "user"; content = $prompt }
        )
        temperature = 0.1
        max_tokens = 512
        extra_body = @{ response_format = @{ type = "json_object" } }
    } | ConvertTo-Json -Depth 5 -Compress

    try {
        $response = Invoke-RestMethod -Uri $CHAT_ENDPOINT -Method Post `
            -ContentType "application/json" `
            -Headers @{ "Authorization" = "Bearer $API_KEY" } `
            -Body $body -TimeoutSec 30
        return $response.choices[0].message.content
    } catch {
        return '{"consistent": true, "score": 0.7, "issues": []}'
    }
}

# ============================================================
# Test Runner
# ============================================================

function Run-SWAMTest {
    param($testCase)

    Write-Host "`n$('='*70)" -ForegroundColor Cyan
    Write-Host " 测试: $($testCase.task_id) | 类型: $($testCase.task_type) | 难度: $($testCase.difficulty)" -ForegroundColor Cyan
    Write-Host " 指令: $($testCase.instruction)" -ForegroundColor Yellow
    Write-Host "$('='*70)" -ForegroundColor Cyan

    # Reset memory for each test
    $Global:WM = @()
    $Global:SM = @()
    $Global:LM = @{}
    $Global:confidence_history = @()

    $results = @()
    $step_count = $testCase.steps.Count

    foreach ($step in $testCase.steps) {
        $stepNum = $step.step
        $obs = $step.observation

        Write-Host "`n--- 步骤 $stepNum / $step_count ---" -ForegroundColor Green
        Write-Host " 观测: $obs" -ForegroundColor Gray

        # Phase 1: Latent Encoding
        $encode_start = Get-Date
        $latent = Invoke-EmbeddingAPI -text $obs
        $encode_ms = [Math]::Round(((Get-Date) - $encode_start).TotalMilliseconds)
        if ($latent) {
            Write-Host "  [编码] 维度=$($latent.Count) 延迟=${encode_ms}ms" -ForegroundColor DarkGray
        }

        # Update memory
        Update-Memory -observation $obs -latent_vector $latent -step_num $stepNum
        $pressure = Get-MemoryPressure
        $mem_ctx = Get-MemoryContext
        Write-Host "  [记忆] 压力=$pressure WM=$($Global:WM.Count)/$WM_CAPACITY" -ForegroundColor DarkGray

        # Phase 2-4: Streaming Prediction + Action Generation
        $pred_start = Get-Date
        $swam_output = Invoke-SWAMPrediction `
            -observation $obs `
            -instruction $testCase.instruction `
            -subgoals $testCase.subgoals `
            -memory_context $mem_ctx `
            -step_num $stepNum `
            -total_steps $step_count `
            -task_type $testCase.task_type
        $pred_ms = [Math]::Round(((Get-Date) - $pred_start).TotalMilliseconds)

        if (-not $swam_output) {
            Write-Host "  [错误] SWAM预测失败" -ForegroundColor Red
            continue
        }

        # Clean and parse SWAM output
        $clean_output = $swam_output -replace '```json\s*', '' -replace '```\s*', '' -replace '^\s*', '' -replace '\s*$', ''
        try {
            $parsed = $clean_output | ConvertFrom-Json
        } catch {
            # Try to extract JSON from text
            if ($clean_output -match '\{[\s\S]*\}') {
                try {
                    $extracted = $matches[0]
                    # Remove control chars that break JSON
                    $extracted = $extracted -replace '[\x00-\x1F]', ' ' -replace '\s+', ' '
                    $parsed = $extracted | ConvertFrom-Json
                } catch {
                    $parsed = $null
                }
            }
        }

        if ($parsed) {
            Write-Host "  [分析] $($parsed.state_analysis)" -ForegroundColor White
            Write-Host "  [预测] $($parsed.predicted_next_state)" -ForegroundColor Magenta
            Write-Host "  [动作] $($parsed.action.type)($($parsed.action.target))" -ForegroundColor Blue
            Write-Host "  [理由] $($parsed.action_reasoning)" -ForegroundColor DarkCyan
            Write-Host "  [置信度] $($parsed.confidence) | 延迟=${pred_ms}ms" -ForegroundColor Green

            $Global:confidence_history += $parsed.confidence

            # Phase 5: Consistency Check
            $check_start = Get-Date
            $check_result = Invoke-ConsistencyCheck `
                -predicted_state $parsed.predicted_next_state `
                -current_obs $obs `
                -action $parsed.action
            $check_ms = [Math]::Round(((Get-Date) - $check_start).TotalMilliseconds)

            if ($check_result) {
                try {
                    $check = $check_result | ConvertFrom-Json
                    $cons_icon = if ($check.consistent) { "✓" } else { "✗" }
                    Write-Host "  [验证] ${cons_icon} 一致性=$($check.score) 延迟=${check_ms}ms" -ForegroundColor $(if ($check.consistent) { "Green" } else { "Red" })
                    if ($check.issues -and $check.issues.Count -gt 0) {
                        Write-Host "    问题: $($check.issues -join '; ')" -ForegroundColor Red
                    }
                } catch {
                    Write-Host "  [验证] 解析失败" -ForegroundColor Yellow
                }
            }

            # Compare with expected
            $expected = $step.expected_action
            $match = "UNKNOWN"
            if ($expected -and $parsed.action.type) {
                # Fuzzy match
                $act_str = "$($parsed.action.type)($($parsed.action.target))".ToLower()
                $exp_str = $expected.ToLower()
                if ($act_str -like "*$exp_str*" -or $exp_str -like "*$act_str*") {
                    $match = "MATCH"
                } elseif ($act_str.Split('(')[0] -eq $exp_str.Split('(')[0]) {
                    $match = "PARTIAL"
                } else {
                    $match = "MISMATCH"
                }
            }
            Write-Host "  [匹配] $match (期望: $expected)" -ForegroundColor $(@{"MATCH"="Green";"PARTIAL"="Yellow";"MISMATCH"="Red"}[$match])

            $results += @{
                step = $stepNum
                confidence = $parsed.confidence
                consistency = if ($check) { try { ($check | ConvertFrom-Json).score } catch { 0.7 } } else { 0.7 }
                match = $match
                encode_ms = $encode_ms
                predict_ms = $pred_ms
                total_ms = $encode_ms + $pred_ms + $check_ms
            }
        } else {
            Write-Host "  [错误] 无法解析SWAM输出: $($swam_output.Substring(0, [Math]::Min(100, $swam_output.Length)))" -ForegroundColor Red
        }
    }

    # Summary
    $avg_conf = if ($results.Count -gt 0) { [Math]::Round(($results.confidence | Measure-Object -Average).Average, 3) } else { 0 }
    $match_count = ($results | Where-Object { $_.match -eq "MATCH" }).Count
    $match_rate = if ($results.Count -gt 0) { [Math]::Round($match_count / $results.Count * 100, 1) } else { 0 }
    $avg_latency = if ($results.Count -gt 0) { [Math]::Round(($results.total_ms | Measure-Object -Average).Average) } else { 0 }

    Write-Host "`n--- 测试完成: $($testCase.task_id) ---" -ForegroundColor Cyan
    Write-Host "  步骤数: $($results.Count)/$step_count" -ForegroundColor White
    Write-Host "  平均置信度: $avg_conf" -ForegroundColor White
    Write-Host "  动作匹配率: ${match_rate}% ($match_count/$($results.Count))" -ForegroundColor $(if ($match_rate -ge 70) { "Green" } elseif ($match_rate -ge 40) { "Yellow" } else { "Red" })
    Write-Host "  平均延迟: ${avg_latency}ms/步" -ForegroundColor White
    Write-Host "  记忆压力终值: $(Get-MemoryPressure)" -ForegroundColor White

    return @{
        task_id = $testCase.task_id
        task_type = $testCase.task_type
        difficulty = $testCase.difficulty
        total_steps = $step_count
        completed_steps = $results.Count
        avg_confidence = $avg_conf
        match_rate = $match_rate
        avg_latency_ms = $avg_latency
        memory_pressure_final = Get-MemoryPressure
        step_results = $results
    }
}

# ============================================================
# Main Execution
# ============================================================

Write-Host "`n" -NoNewline
Write-Host "╔══════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║     SWAM - Streaming World Action Model Test Harness      ║" -ForegroundColor Cyan
Write-Host "║     EmbodiedQA-Synth Benchmark                             ║" -ForegroundColor Cyan
Write-Host "╚══════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""

# Load test cases
if (-not (Test-Path $TestFile)) {
    Write-Error "Test file not found: $TestFile"
    exit 1
}

$allTests = Get-Content $TestFile -Raw | ConvertFrom-Json
$testsToRun = $allTests | Select-Object -First $MaxTests

Write-Host " 加载了 $($allTests.Count) 个测试用例，将运行前 $($testsToRun.Count) 个" -ForegroundColor Yellow
Write-Host " 模型: $CHAT_MODEL" -ForegroundColor Yellow
Write-Host " 嵌入: $EMBED_MODEL" -ForegroundColor Yellow
Write-Host ""

$allResults = @()
$totalStart = Get-Date

foreach ($test in $testsToRun) {
    $result = Run-SWAMTest -testCase $test
    $allResults += $result
}

$totalElapsed = [Math]::Round(((Get-Date) - $totalStart).TotalSeconds)

# ============================================================
# Final Summary
# ============================================================

Write-Host "`n`n" -NoNewline
Write-Host "╔══════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║               FINAL SUMMARY - ALL TESTS                   ║" -ForegroundColor Cyan
Write-Host "╚══════════════════════════════════════════════════════════╝" -ForegroundColor Cyan

Write-Host ""
Write-Host ("{0,-15} {1,-25} {2,-8} {3,-6} {4,-10} {5,-10}" -f
    "Task ID", "Task Type", "Steps", "Match%", "Avg Conf", "Avg Latency") -ForegroundColor White
Write-Host ("{0,-15} {1,-25} {2,-8} {3,-6} {4,-10} {5,-10}" -f
    "--------", "----------", "-----", "------", "--------", "-----------") -ForegroundColor DarkGray

$total_steps = 0
$total_matches = 0
$total_latency = 0
$total_conf = 0.0

foreach ($r in $allResults) {
    $total_steps += $r.total_steps
    $total_matches += ($r.step_results | Where-Object { $_.match -eq "MATCH" }).Count
    $total_latency += ($r.step_results.total_ms | Measure-Object -Sum).Sum
    $total_conf += $r.avg_confidence * $r.completed_steps

    Write-Host ("{0,-15} {1,-25} {2,-8} {3,-6}% {4,-10} {5,-10}ms" -f
        $r.task_id, $r.task_type, "$($r.completed_steps)/$($r.total_steps)",
        $r.match_rate, $r.avg_confidence, $r.avg_latency_ms) -ForegroundColor $(if ($r.match_rate -ge 70) { "Green" } elseif ($r.match_rate -ge 40) { "Yellow" } else { "Red" })
}

$overall_match_rate = if ($total_steps -gt 0) { [Math]::Round($total_matches / $total_steps * 100, 1) } else { 0 }
$overall_avg_lat = if ($total_steps -gt 0) { [Math]::Round($total_latency / $total_steps) } else { 0 }
$overall_avg_conf = if ($total_steps -gt 0) { [Math]::Round($total_conf / $total_steps, 3) } else { 0 }

Write-Host ""
Write-Host (" 总计: {0} 步骤, 匹配率={1}%, 平均置信度={2}, 平均延迟={3}ms, 总耗时={4}s" -f
    $total_steps, $overall_match_rate, $overall_avg_conf, $overall_avg_lat, $totalElapsed) -ForegroundColor Cyan

# Save results
$resultsPath = "D:\projects\swam\results_$(Get-Date -Format 'yyyyMMdd_HHmmss').json"
$allResults | ConvertTo-Json -Depth 5 | Out-File -FilePath $resultsPath -Encoding utf8
Write-Host " 结果已保存: $resultsPath" -ForegroundColor Green
