#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::fs::{self, OpenOptions};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};
use tauri::{Manager, RunEvent};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

struct BackendChild(Mutex<Option<Child>>);

fn port_open(port: u16) -> bool {
    TcpStream::connect_timeout(
        &format!("127.0.0.1:{}", port).parse().unwrap(),
        Duration::from_millis(200),
    )
    .is_ok()
}

fn find_studio_root() -> Option<PathBuf> {
    if let Ok(env_root) = std::env::var("HOLORESNET_STUDIO_ROOT") {
        let p = PathBuf::from(env_root);
        if p.join("backend").join("run_server.py").is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur: Option<&Path> = exe.parent();
        for _ in 0..8 {
            if let Some(dir) = cur {
                if dir.join("backend").join("run_server.py").is_file() {
                    return Some(dir.to_path_buf());
                }
                cur = dir.parent();
            }
        }
    }
    let fallback = PathBuf::from(r"E:\processing program\holoresnet_studio");
    if fallback.join("backend").join("run_server.py").is_file() {
        return Some(fallback);
    }
    None
}

fn spawn_local_backend() -> Option<Child> {
    let port: u16 = std::env::var("HOLORESNET_STUDIO_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8765);

    if port_open(port) {
        return None;
    }

    let root = find_studio_root()?;
    let py = root.join(".venv").join("Scripts").join("python.exe");
    let script = root.join("backend").join("run_server.py");
    if !py.is_file() || !script.is_file() {
        return None;
    }

    let log_dir = root.join("studio_data");
    let _ = fs::create_dir_all(&log_dir);
    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_dir.join("backend_desktop.log"))
        .ok();

    let host = std::env::var("HOLORESNET_STUDIO_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let mut cmd = Command::new(py);
    cmd.arg(script)
        .arg("--host")
        .arg(host)
        .arg("--port")
        .arg(port.to_string())
        .current_dir(&root)
        .stdin(Stdio::null());

    if let Some(f) = log_file {
        if let Ok(f_err) = f.try_clone() {
            cmd.stdout(Stdio::from(f)).stderr(Stdio::from(f_err));
        }
    }

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let child = cmd.spawn().ok()?;

    // Wait briefly (up to 6s) for FastAPI to bind port so the UI connects immediately on first frame
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(6) {
        if port_open(port) {
            break;
        }
        thread::sleep(Duration::from_millis(120));
    }

    Some(child)
}

fn main() {
    let backend_child = spawn_local_backend();
    let app = tauri::Builder::default()
        .manage(BackendChild(Mutex::new(backend_child)))
        .build(tauri::generate_context!())
        .expect("error while building HoloResNet Studio desktop app");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(state) = app_handle.try_state::<BackendChild>() {
                if let Ok(mut guard) = state.0.lock() {
                    if let Some(mut child) = guard.take() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                }
            }
        }
    });
}
