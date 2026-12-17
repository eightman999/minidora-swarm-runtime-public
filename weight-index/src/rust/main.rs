//! CLI & MCP entrypoint for `widx` (Minidora-Swarm x Static Weight Index).

use std::path::PathBuf;
use std::process;
use widx::json::{parse_json, JsonValue};
use widx::mcp::{default_root, serve_stdio, tools_list_json, RuntimeState};
use widx::widx_format::WidxFile;

fn print_usage() {
    eprintln!(
        "widx {} - Minidora-Swarm x Static Weight Index\n\
         Usage:\n\
         \twidx [--root DIR] [--index FILE] status\n\
         \twidx [--root DIR] [--index FILE] verify\n\
         \twidx [--root DIR] [--index FILE] tools\n\
         \twidx [--root DIR] [--index FILE] call <tool_name> '<json_args>'\n\
         \twidx [--root DIR] [--index FILE] mcp\n\
         \twidx --version",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut root: Option<PathBuf> = None;
    let mut index: Option<PathBuf> = None;
    let mut pos = 0usize;

    while pos < args.len() {
        match args[pos].as_str() {
            "--version" | "-V" => {
                println!("widx {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "--help" | "-h" => {
                print_usage();
                return;
            }
            "--root" => {
                if pos + 1 >= args.len() {
                    eprintln!("--root requires an argument");
                    process::exit(2);
                }
                root = Some(PathBuf::from(&args[pos + 1]));
                pos += 2;
            }
            "--index" => {
                if pos + 1 >= args.len() {
                    eprintln!("--index requires an argument");
                    process::exit(2);
                }
                index = Some(PathBuf::from(&args[pos + 1]));
                pos += 2;
            }
            _ => break,
        }
    }

    let sub = args.get(pos).map(|s| s.as_str()).unwrap_or("status");
    let mut state = RuntimeState::new(root.unwrap_or_else(default_root), index);

    match sub {
        "mcp" => {
            if let Err(e) = serve_stdio(&mut state) {
                eprintln!("mcp error: {}", e);
                process::exit(1);
            }
        }
        "tools" => {
            println!("{}", tools_list_json().to_json_string());
        }
        "status" => match state.tool_status() {
            Ok(v) => println!("{}", v.to_json_string()),
            Err(e) => {
                eprintln!("status error: {}", e);
                process::exit(1);
            }
        },
        "verify" => {
            match WidxFile::open_and_verify(&state.index_path, true) {
                Ok(wf) => match wf.verify_shards_stat() {
                    Ok(()) => {
                        let out = JsonValue::object([
                            ("ok", JsonValue::from(true)),
                            ("index", JsonValue::from(state.index_path.display().to_string())),
                            ("shards_verified", JsonValue::from(wf.shards.len())),
                            ("experts", JsonValue::from(wf.experts.len())),
                            ("tail_sha256", JsonValue::from(widx::sha256::to_hex(&wf.tail_sha256))),
                        ]);
                        println!("{}", out.to_json_string());
                    }
                    Err(e) => {
                        eprintln!("shard verify failed: {}", e);
                        process::exit(1);
                    }
                },
                Err(e) => {
                    eprintln!("widx verify failed: {}", e);
                    process::exit(1);
                }
            }
        }
        "call" => {
            let tool = match args.get(pos + 1) {
                Some(t) => t.as_str(),
                None => {
                    eprintln!("call requires <tool_name>");
                    process::exit(2);
                }
            };
            let raw_args = args.get(pos + 2).map(|s| s.as_str()).unwrap_or("{}");
            let parsed = match parse_json(raw_args) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("invalid json args: {}", e);
                    process::exit(2);
                }
            };
            match state.call_tool(tool, &parsed) {
                Ok(v) => println!("{}", v.to_json_string()),
                Err(e) => {
                    eprintln!("tool '{}' error: {}", tool, e);
                    process::exit(1);
                }
            }
        }
        _ => {
            print_usage();
            process::exit(2);
        }
    }
}
