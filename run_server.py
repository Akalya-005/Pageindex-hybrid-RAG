import socket
import subprocess
import time
import sys
import uvicorn

def is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('127.0.0.1', port)) == 0

def get_pid_on_port(port: int):
    try:
        output = subprocess.check_output(f'netstat -ano | findstr :{port}', shell=True, text=True)
        for line in output.strip().split('\n'):
            parts = line.split()
            if len(parts) >= 5 and parts[1].endswith(f':{port}'):
                return int(parts[-1])
    except Exception:
        pass
    return None

def kill_process(pid: int) -> bool:
    try:
        tasklist_out = subprocess.check_output(f'tasklist /FI "PID eq {pid}"', shell=True, text=True)
        tasklist_lower = tasklist_out.lower()
        if "python" in tasklist_lower or "uvicorn" in tasklist_lower or "cmd" in tasklist_lower or "powershell" in tasklist_lower:
            print(f"[*] Terminating conflicting process (PID {pid})...")
            subprocess.run(f'taskkill /F /PID {pid}', shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        else:
            print(f"[!] Process PID {pid} does not appear to be python/uvicorn. Skipping taskkill to prevent system instability.")
    except Exception as e:
        print(f"[!] Failed to terminate process PID {pid}: {e}")
    return False

def main():
    target_ports = [8000, 8001, 8080]
    selected_port = None

    # Check port 8000 first
    port = 8000
    if is_port_in_use(port):
        print(f"[!] Port {port} is currently in use.")
        pid = get_pid_on_port(port)
        if pid:
            print(f"[*] Found process PID {pid} occupying port {port}.")
            if kill_process(pid):
                # Wait for port release
                for _ in range(5):
                    time.sleep(0.5)
                    if not is_port_in_use(port):
                        print(f"[+] Port {port} successfully released!")
                        selected_port = port
                        break
        
        if not selected_port:
            print(f"[!] Port {port} could not be released. Finding alternative ports...")
    else:
        selected_port = port

    # If 8000 is still busy or failed, try 8001 then 8080
    if not selected_port:
        for p in target_ports[1:]:
            if not is_port_in_use(p):
                selected_port = p
                print(f"[+] Found available port: {selected_port}")
                break

    if not selected_port:
        print("[CRITICAL] None of the ports (8000, 8001, 8080) are available. Exiting.")
        sys.exit(1)

    print(f"\n============================================================\n")
    print(f"[*] Starting PageIndex Hybrid RAG Server on http://127.0.0.1:{selected_port}")
    print(f"\n============================================================\n")

    uvicorn.run("app.main:app", host="127.0.0.1", port=selected_port)

if __name__ == "__main__":
    main()
