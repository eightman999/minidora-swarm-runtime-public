mod imozuru;
mod json;
mod mcp;
mod safety;
mod store;
mod tools;

use crate::json::{parse_json, JsonValue};
use crate::mcp::{serve_stdio, EngineState};
use std::env;
use std::path::PathBuf;
use std::process;

const USAGE: &str = "\
minidora-engine — Unified Rust Research & Memory Runtime + MCP Server
Fuses Babelea (v0.2.0) + RustXNG + RustScrapling + Mekiki + Imozuru.

USAGE:
  minidora-engine [--root DIR] mcp
  minidora-engine [--root DIR] status
  minidora-engine [--root DIR] call <TOOL_NAME> '<JSON_ARGS>'
  minidora-engine [--root DIR] tools
  minidora-engine --version

ENV:
  MINIDORA_ENGINE_ROOT      Runtime root directory (default: current directory)
  MINIDORA_RUSTXNG_PROFILE  RustXNG profile: standard (default) | clean
  MINIDORA_RUSTXNG_URL      Optional localhost RustXNG URL for Mekiki --search-url
";

fn main() {
    let mut args = env::args().skip(1).peekable();
    let mut root = env::var("MINIDORA_ENGINE_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    while let Some(arg) = args.peek() {
        match arg.as_str() {
            "--root" => {
                args.next();
                let Some(dir) = args.next() else {
                    eprintln!("error: --root requires a path");
                    process::exit(2);
                };
                root = PathBuf::from(dir);
            }
            "-V" | "--version" => {
                println!("minidora-engine {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "-h" | "--help" => {
                print!("{USAGE}");
                return;
            }
            _ => break,
        }
    }

    let Some(cmd) = args.next() else {
        print!("{USAGE}");
        process::exit(2);
    };

    if cmd == "tools" {
        println!("{}", mcp::tool_schemas().to_json_string());
        return;
    }

    let mut state = match EngineState::open(root) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error initializing minidora-engine: {e}");
            process::exit(1);
        }
    };

    match cmd.as_str() {
        "mcp" => {
            if let Err(e) = serve_stdio(&mut state) {
                eprintln!("mcp server I/O error: {e}");
                process::exit(1);
            }
        }
        "status" => match state.call_tool(
            "engine_status",
            &JsonValue::object(Vec::<(&str, JsonValue)>::new()),
        ) {
            Ok(v) => println!("{}", v.to_json_string()),
            Err(e) => {
                eprintln!("error: {e}");
                process::exit(1);
            }
        },
        "call" => {
            let Some(tool) = args.next() else {
                eprintln!("usage: minidora-engine call <TOOL_NAME> '<JSON_ARGS>'");
                process::exit(2);
            };
            let raw_json = args.next().unwrap_or_else(|| "{}".to_owned());
            let parsed = match parse_json(&raw_json) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("invalid JSON arguments: {e}");
                    process::exit(2);
                }
            };
            match state.call_tool(&tool, &parsed) {
                Ok(v) => println!("{}", v.to_json_string()),
                Err(e) => {
                    eprintln!("tool error: {e}");
                    process::exit(1);
                }
            }
        }
        other => {
            eprintln!("unknown subcommand '{other}'\n\n{USAGE}");
            process::exit(2);
        }
    }
}
