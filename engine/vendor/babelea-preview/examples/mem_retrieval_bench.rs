//! Real Babelea `MemoryIndex` retrieval benchmark on LoCoMo (1,986 Q) and
//! LongMemEval-S (500 Q) at an exact 500-token `o200k_base` budget.
//!
//! Usage:
//!   cargo run --release --example mem_retrieval_bench -- <locomo_eval.tsv> <lme_eval.tsv> <out.json>

use babelea::fact::Day;
use babelea::memory::{MemoryConfig, MemoryIndex};
use babelea::tokenizer::O200kTokenizer;
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

struct TurnRec {
    sess_id: String,
    turn_id: String,
    day: Day,
    text: String,
}

struct LocoQa {
    cat: usize,
    ev_turns: Vec<String>,
    ev_sessions: Vec<String>,
    question: String,
}

struct LocoConv {
    turns: Vec<TurnRec>,
    qas: Vec<LocoQa>,
}

struct LmeInst {
    qtype: String,
    qday: Day,
    ev_sessions: Vec<String>,
    ev_turns: Vec<String>,
    question: String,
    turns: Vec<TurnRec>,
}

#[derive(Default, Clone)]
struct Bucket {
    n_turn_q: usize,
    turn_full_hits: usize,
    turn_mean_sum: f64,
    n_sess_q: usize,
    sess_full_hits: usize,
}

impl Bucket {
    fn record(
        &mut self,
        ev_turns: &[String],
        ev_sessions: &[String],
        recalled_turns: &HashSet<String>,
        recalled_sessions: &HashSet<String>,
    ) {
        if !ev_turns.is_empty() {
            self.n_turn_q += 1;
            let hit = ev_turns.iter().filter(|t| recalled_turns.contains(*t)).count();
            if hit == ev_turns.len() {
                self.turn_full_hits += 1;
            }
            self.turn_mean_sum += (hit as f64) / (ev_turns.len() as f64);
        }
        if !ev_sessions.is_empty() {
            self.n_sess_q += 1;
            let s_hit = ev_sessions
                .iter()
                .filter(|s| recalled_sessions.contains(*s))
                .count();
            if s_hit == ev_sessions.len() {
                self.sess_full_hits += 1;
            }
        }
    }

    fn merge(&mut self, other: &Bucket) {
        self.n_turn_q += other.n_turn_q;
        self.turn_full_hits += other.turn_full_hits;
        self.turn_mean_sum += other.turn_mean_sum;
        self.n_sess_q += other.n_sess_q;
        self.sess_full_hits += other.sess_full_hits;
    }

    fn turn_pct(&self) -> f64 {
        if self.n_turn_q == 0 {
            0.0
        } else {
            100.0 * (self.turn_full_hits as f64) / (self.n_turn_q as f64)
        }
    }

    fn mean_pct(&self) -> f64 {
        if self.n_turn_q == 0 {
            0.0
        } else {
            100.0 * self.turn_mean_sum / (self.n_turn_q as f64)
        }
    }

    fn sess_pct(&self) -> f64 {
        if self.n_sess_q == 0 {
            0.0
        } else {
            100.0 * (self.sess_full_hits as f64) / (self.n_sess_q as f64)
        }
    }
}

fn split_csv(s: &str) -> Vec<String> {
    if s.is_empty() {
        Vec::new()
    } else {
        s.split(',').filter(|x| !x.is_empty()).map(str::to_string).collect()
    }
}

fn load_locomo(path: &str) -> Vec<LocoConv> {
    let f = File::open(path).expect("open locomo_eval.tsv");
    let mut convs = Vec::new();
    let mut cur: Option<LocoConv> = None;
    for line in BufReader::new(f).lines() {
        let line = line.unwrap();
        let mut parts = line.splitn(5, '\t');
        let tag = parts.next().unwrap_or("");
        match tag {
            "CONV" => {
                if let Some(c) = cur.take() {
                    convs.push(c);
                }
                cur = Some(LocoConv {
                    turns: Vec::new(),
                    qas: Vec::new(),
                });
            }
            "TURN" => {
                if let Some(c) = cur.as_mut() {
                    let sess_id = parts.next().unwrap_or("").to_string();
                    let turn_id = parts.next().unwrap_or("").to_string();
                    let day: Day = parts.next().unwrap_or("19500").parse().unwrap_or(19500);
                    let text = parts.next().unwrap_or("").to_string();
                    c.turns.push(TurnRec {
                        sess_id,
                        turn_id,
                        day,
                        text,
                    });
                }
            }
            "QA" => {
                if let Some(c) = cur.as_mut() {
                    let cat: usize = parts.next().unwrap_or("0").parse().unwrap_or(0);
                    let ev_turns = split_csv(parts.next().unwrap_or(""));
                    let ev_sessions = split_csv(parts.next().unwrap_or(""));
                    let question = parts.next().unwrap_or("").to_string();
                    c.qas.push(LocoQa {
                        cat,
                        ev_turns,
                        ev_sessions,
                        question,
                    });
                }
            }
            _ => {}
        }
    }
    if let Some(c) = cur {
        convs.push(c);
    }
    convs
}

fn load_lme(path: &str) -> Vec<LmeInst> {
    let f = File::open(path).expect("open lme_eval.tsv");
    let mut insts = Vec::new();
    let mut cur: Option<LmeInst> = None;
    for line in BufReader::new(f).lines() {
        let line = line.unwrap();
        let tag = line.split('\t').next().unwrap_or("");
        match tag {
            "INST" => {
                let mut parts = line.splitn(6, '\t');
                let _tag = parts.next();
                let _qi = parts.next();
                let qtype = parts.next().unwrap_or("").to_string();
                let qday: Day = parts.next().unwrap_or("19500").parse().unwrap_or(19500);
                let ev_sessions = split_csv(parts.next().unwrap_or(""));
                let question = parts.next().unwrap_or("").to_string();
                cur = Some(LmeInst {
                    qtype,
                    qday,
                    ev_sessions,
                    ev_turns: Vec::new(),
                    question,
                    turns: Vec::new(),
                });
            }
            "TURN" => {
                if let Some(inst) = cur.as_mut() {
                    let mut parts = line.splitn(5, '\t');
                    let _tag = parts.next();
                    let sess_id = parts.next().unwrap_or("").to_string();
                    let turn_id = parts.next().unwrap_or("").to_string();
                    let day: Day = parts.next().unwrap_or("19500").parse().unwrap_or(19500);
                    let text = parts.next().unwrap_or("").to_string();
                    inst.turns.push(TurnRec {
                        sess_id,
                        turn_id,
                        day,
                        text,
                    });
                }
            }
            "END" => {
                if let Some(mut inst) = cur.take() {
                    let ev_str = line.split_once('\t').map(|x| x.1).unwrap_or("");
                    inst.ev_turns = split_csv(ev_str);
                    insts.push(inst);
                }
            }
            _ => {}
        }
    }
    insts
}

fn run_locomo(tok: &O200kTokenizer, convs: &[LocoConv], cfg: &MemoryConfig) -> (Bucket, BTreeMap<usize, Bucket>) {
    let t0 = Instant::now();
    let overall = Mutex::new(Bucket::default());
    let by_cat: Mutex<BTreeMap<usize, Bucket>> = Mutex::new(BTreeMap::new());
    let next_idx = AtomicUsize::new(0);

    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| loop {
                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                if i >= convs.len() {
                    break;
                }
                let conv = &convs[i];
                let mut mem = MemoryIndex::new();
                for turn in &conv.turns {
                    mem.add_turn(tok, &turn.sess_id, &turn.turn_id, turn.day, &turn.text);
                }
                let mut local_overall = Bucket::default();
                let mut local_cats: BTreeMap<usize, Bucket> = BTreeMap::new();
                for qa in &conv.qas {
                    let pack = mem.retrieve_and_pack(tok, &qa.question, cfg);
                    assert!(pack.total_tokens <= cfg.budget_tokens);
                    let r_turns: HashSet<String> = pack.hits.iter().map(|h| h.turn_id.clone()).collect();
                    let r_sess: HashSet<String> = pack.hits.iter().map(|h| h.session_id.clone()).collect();
                    local_overall.record(&qa.ev_turns, &qa.ev_sessions, &r_turns, &r_sess);
                    local_cats.entry(qa.cat).or_default().record(
                        &qa.ev_turns,
                        &qa.ev_sessions,
                        &r_turns,
                        &r_sess,
                    );
                }
                overall.lock().unwrap().merge(&local_overall);
                let mut guard = by_cat.lock().unwrap();
                for (k, v) in local_cats {
                    guard.entry(k).or_default().merge(&v);
                }
            });
        }
    });

    let ov = overall.into_inner().unwrap();
    let cats = by_cat.into_inner().unwrap();
    eprintln!(
        "LoCoMo done in {:.1}s: n_turn={} TURN={:.1}% MEAN={:.1}% SESSION={:.1}%",
        t0.elapsed().as_secs_f64(),
        ov.n_turn_q,
        ov.turn_pct(),
        ov.mean_pct(),
        ov.sess_pct()
    );
    (ov, cats)
}

fn run_lme(tok: &O200kTokenizer, insts: &[LmeInst], cfg: &MemoryConfig) -> (Bucket, BTreeMap<String, Bucket>) {
    let t0 = Instant::now();
    let overall = Mutex::new(Bucket::default());
    let by_type: Mutex<BTreeMap<String, Bucket>> = Mutex::new(BTreeMap::new());
    let next_idx = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);

    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| loop {
                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                if i >= insts.len() {
                    break;
                }
                let inst = &insts[i];
                let mut mem = MemoryIndex::new();
                for turn in &inst.turns {
                    mem.add_turn(tok, &turn.sess_id, &turn.turn_id, turn.day, &turn.text);
                }
                let pack = mem.retrieve_and_pack_at(tok, &inst.question, Some(inst.qday), cfg);
                assert!(pack.total_tokens <= cfg.budget_tokens);
                let r_turns: HashSet<String> = pack.hits.iter().map(|h| h.turn_id.clone()).collect();
                let r_sess: HashSet<String> = pack.hits.iter().map(|h| h.session_id.clone()).collect();
                let mut b = Bucket::default();
                b.record(&inst.ev_turns, &inst.ev_sessions, &r_turns, &r_sess);

                overall.lock().unwrap().merge(&b);
                by_type
                    .lock()
                    .unwrap()
                    .entry(inst.qtype.clone())
                    .or_default()
                    .merge(&b);

                let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                if d % 100 == 0 || d == insts.len() {
                    eprintln!("  LME progress: {d}/{} ({:.1}s)", insts.len(), t0.elapsed().as_secs_f64());
                }
            });
        }
    });

    let ov = overall.into_inner().unwrap();
    let types = by_type.into_inner().unwrap();
    eprintln!(
        "LongMemEval-S done in {:.1}s: n_turn={} TURN={:.1}% MEAN={:.1}% SESSION={:.1}%",
        t0.elapsed().as_secs_f64(),
        ov.n_turn_q,
        ov.turn_pct(),
        ov.mean_pct(),
        ov.sess_pct()
    );
    (ov, types)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: mem_retrieval_bench <locomo_eval.tsv> <lme_eval.tsv> <out.json>");
        std::process::exit(2);
    }
    let tok = O200kTokenizer::try_new().expect("o200k_base tokenizer");
    let cfg = MemoryConfig {
        budget_tokens: 500,
        max_excerpt_tokens: 8,
        ..MemoryConfig::default()
    };

    let convs = load_locomo(&args[0]);
    let (loco_ov, loco_cats) = run_locomo(&tok, &convs, &cfg);

    let insts = load_lme(&args[1]);
    let (lme_ov, lme_types) = run_lme(&tok, &insts, &cfg);

    let c = |k: usize| loco_cats.get(&k).map(|b| b.turn_pct()).unwrap_or(0.0);
    let lt = |k: &str| lme_types.get(k).map(|b| b.turn_pct()).unwrap_or(0.0);

    let json = format!(
        r#"{{
  "budget_tokens": {},
  "max_excerpt_tokens": {},
  "tokenizer": "o200k_base",
  "locomo_overall": {{
    "n_turn": {},
    "TURN": {:.1},
    "MEAN": {:.1},
    "SESSION": {:.1}
  }},
  "locomo_by_category": {{
    "C1 MH": {:.1},
    "C2 Temp": {:.1},
    "C3 OD": {:.1},
    "C4 SH": {:.1},
    "C5 ADV": {:.1}
  }},
  "lme_overall": {{
    "n_turn": {},
    "TURN": {:.1},
    "MEAN": {:.1},
    "SESSION": {:.1}
  }},
  "lme_by_category": {{
    "SSU": {:.1},
    "SSA": {:.1},
    "SSP": {:.1},
    "Multi": {:.1},
    "Temp": {:.1},
    "KU": {:.1}
  }}
}}
"#,
        cfg.budget_tokens,
        cfg.max_excerpt_tokens,
        loco_ov.n_turn_q,
        loco_ov.turn_pct(),
        loco_ov.mean_pct(),
        loco_ov.sess_pct(),
        c(1),
        c(2),
        c(3),
        c(4),
        c(5),
        lme_ov.n_turn_q,
        lme_ov.turn_pct(),
        lme_ov.mean_pct(),
        lme_ov.sess_pct(),
        lt("single-session-user"),
        lt("single-session-assistant"),
        lt("single-session-preference"),
        lt("multi-session"),
        lt("temporal-reasoning"),
        lt("knowledge-update"),
    );

    std::fs::write(&args[2], &json).expect("write out.json");
    println!("{json}");
}
