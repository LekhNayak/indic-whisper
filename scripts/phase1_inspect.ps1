# Read-only hardware report. Run: powershell -File scripts\phase1_inspect.ps1
$os = Get-CimInstance Win32_OperatingSystem; $cs = Get-CimInstance Win32_ComputerSystem; $cpu = Get-CimInstance Win32_Processor
"Date: $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
"OS: $($os.Caption) $($os.Version) $($os.OSArchitecture)"
"Machine: $($cs.Manufacturer) $($cs.Model)"
"CPU: $($cpu.Name) | $($cpu.NumberOfCores) cores | $($cpu.NumberOfLogicalProcessors) threads"
"RAM: $([math]::Round($cs.TotalPhysicalMemory/1GB,1)) GB total | $([math]::Round($os.FreePhysicalMemory/1MB,2)) GB free"
"Virtual memory: $([math]::Round($os.TotalVirtualMemorySize/1MB,1)) GB limit | $([math]::Round($os.FreeVirtualMemory/1MB,2)) GB free"
Get-CimInstance Win32_VideoController | ForEach-Object { "GPU: $($_.Name) | driver $($_.DriverVersion)" }
"nvidia-smi: $(if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {'found'} else {'not found'})"
Get-Volume | Where-Object DriveLetter | ForEach-Object { "Disk $($_.DriveLetter): $([math]::Round($_.SizeRemaining/1GB,1)) GB free of $([math]::Round($_.Size/1GB,1)) GB" }
"Pythons:"; py -0
