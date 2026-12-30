#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};
use tauri::{Manager, RunEvent, WebviewUrl, WebviewWindowBuilder};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

struct OwnedBackend {
    child: Child,
    stop_file: PathBuf,
}

struct BackendChild(Mutex<Option<OwnedBackend>>);

fn port_open(port: u16) -> bool {
    TcpStream::connect_timeout(
        &format!("127.0.0.1:{}", port).parse().unwrap(),
        Duration::from_millis(200),
    )
    .is_ok()
}

fn studio_ready(port: u16) -> bool {
    let response = (|| -> Option<String> {
        let mut stream = TcpStream::connect_timeout(
            &format!("127.0.0.1:{port}").parse().ok()?,
            Duration::from_millis(250),
        )
        .ok()?;
        stream
            .set_read_timeout(Some(Duration::from_millis(600)))
            .ok()?;
        stream
            .write_all(b"GET /api/health HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            .ok()?;
        let mut response = String::new();
        stream.take(16 * 1024).read_to_string(&mut response).ok()?;
        Some(response)
    })();
    response
        .as_deref()
        .and_then(|response| {
            let (headers, body) = response.split_once("\r\n\r\n")?;
            if headers.lines().next()?.split_ascii_whitespace().nth(1)? != "200" {
                return None;
            }
            serde_json::from_str::<serde_json::Value>(body).ok()
        })
        .is_some_and(|body| body["status"] == "ok" && body["service"] == "holoresnet-studio")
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

fn spawn_local_backend(port: u16) -> (Option<OwnedBackend>, Option<String>) {
    if port_open(port) {
        return if studio_ready(port) {
            (None, None)
        } else {
            (
                None,
                Some(format!(
                    "端口 {port} 已被其他服务占用。请在连接设置中选择 Studio 后端。"
                )),
            )
        };
    }

    let Some(root) = find_studio_root() else {
        return (None, Some("未找到 Studio 后端目录。".into()));
    };
    let py = root.join(".venv").join("Scripts").join("python.exe");
    let script = root.join("backend").join("run_server.py");
    if !py.is_file() || !script.is_file() {
        return (None, Some("未找到 Studio Python 环境或启动脚本。".into()));
    }

    let log_dir = std::env::var_os("HOLORESNET_STUDIO_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("studio_data"));
    let _ = fs::create_dir_all(&log_dir);
    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_dir.join("backend_desktop.log"))
        .ok();

    let host = std::env::var("HOLORESNET_STUDIO_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let owner = std::process::id();
    let stop_file = std::env::temp_dir().join(format!("holoresnet-studio-{owner}-{port}.stop"));
    let _ = fs::remove_file(&stop_file);
    let mut cmd = Command::new(py);
    cmd.arg(script)
        .arg("--host")
        .arg(host)
        .arg("--port")
        .arg(port.to_string())
        .arg("--desktop-stop-file")
        .arg(&stop_file)
        .arg("--desktop-owner")
        .arg(owner.to_string())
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

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) => return (None, Some(format!("Studio 后端启动失败：{err}"))),
    };

    // Wait briefly (up to 6s) for FastAPI to bind port so the UI connects immediately on first frame
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(6) {
        if studio_ready(port) {
            return (Some(OwnedBackend { child, stop_file }), None);
        }
        if child.try_wait().ok().flatten().is_some() {
            return (
                None,
                Some("Studio 后端启动后退出，请查看 backend_desktop.log。".into()),
            );
        }
        thread::sleep(Duration::from_millis(120));
    }

    // The local service may still be importing dependencies. The UI retries this address.
    (Some(OwnedBackend { child, stop_file }), None)
}

fn main() {
    let port = std::env::var("HOLORESNET_STUDIO_PORT")
        .ok()
        .and_then(|v| v.parse::<u16>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(8765);
    let (backend_child, startup_error) = spawn_local_backend(port);
    let script = format!(
        "window.__STUDIO_API_PORT__ = {port}; window.__STUDIO_STARTUP_ERROR__ = {};",
        serde_json::to_string(&startup_error).unwrap_or_else(|_| "null".into())
    );
    let app = tauri::Builder::default()
        .manage(BackendChild(Mutex::new(backend_child)))
        .setup(move |app| {
            let mut window = app.config().app.windows[0].clone();
            window.url = WebviewUrl::App(format!("index.html?studio_port={port}").into());
            WebviewWindowBuilder::from_config(app, &window)?
                .initialization_script(script.clone())
                .build()?;
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building HoloResNet Studio desktop app");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(state) = app_handle.try_state::<BackendChild>() {
                if let Ok(mut guard) = state.0.lock() {
                    if let Some(OwnedBackend {
                        mut child,
                        stop_file,
                    }) = guard.take()
                    {
                        let _ = fs::write(&stop_file, b"close");
                        let deadline = Instant::now() + Duration::from_secs(12);
                        while child.try_wait().ok().flatten().is_none() {
                            if Instant::now() >= deadline {
                                let _ = child.kill();
                                let _ = child.wait();
                                break;
                            }
                            thread::sleep(Duration::from_millis(100));
                        }
                        let _ = fs::remove_file(&stop_file);
                    }
                }
            }
        }
    });
}
