//! Opt-in tests for two physical HIP GPUs; no downloaded model needed.
//! `STRATA_PF_ADAPT=0 STRATA_PF_PIPE=1 cargo test --locked --test hip_multi_device -- --include-ignored --nocapture --test-threads=1`

#[allow(dead_code)]
#[path = "../src/testutil.rs"]
mod fixture;

use libloading::Library;
use rusting_strata::{backend::{self, Backend, Buf}, gguf::Gguf, gpu_model::GpuModel, model::{Model, State}};
use std::{ffi::{c_int, c_void}, path::PathBuf, thread};

/// Ask the runtime, not the backend, where the allocation landed. GPU names and successful copies don't prove placement.
struct HipProbe(Library);
impl HipProbe {
    fn open() -> Self {
        let name = std::env::var_os("STRATA_HIP").unwrap_or_else(|| "libamdhip64.so".into());
        Self(unsafe { Library::new(&name) }.unwrap_or_else(|e| panic!("HIP pointer probe could not open {name:?}: {e}")))
    }

    fn assert_on(&self, buf: &Buf, gpu: usize) {
        // hip_runtime_api.h and driver_types.h: hipDeviceptr_t is void*, and both queried attributes write 32 bits.
        const MEMORY_TYPE: c_int = 2;
        const DEVICE_ORDINAL: c_int = 9;
        const DEVICE_MEMORY: c_int = 2;
        let get = unsafe { self.0.get::<unsafe extern "C" fn(*mut c_void, c_int, *mut c_void) -> c_int>(b"hipPointerGetAttribute\0") }.unwrap();
        let attr = |key| {
            let mut value: c_int = -1;
            let status = unsafe { get((&mut value as *mut c_int).cast(), key, buf.addr() as *mut c_void) };
            assert_eq!(status, 0, "hipPointerGetAttribute({key}) on GPU {gpu}");
            value
        };
        assert_eq!(attr(MEMORY_TYPE), DEVICE_MEMORY, "not device memory on GPU {gpu}");
        assert_eq!(attr(DEVICE_ORDINAL), gpu as c_int, "allocation from HIP backend {gpu} landed on the wrong GPU");
    }
}

fn open_hip(devices: &[usize]) -> Vec<Box<dyn Backend>> {
    backend::open_all(Some("hip"), devices).unwrap_or_else(|e| panic!("opening HIP devices {devices:?}: {e:#}"))
}

const N: usize = 259; // A tail beyond one block of the add kernel.
fn values(i: usize) -> Vec<f32> { (0..N).map(|j| j as f32 + 1000.0 * (i + 1) as f32).collect() }

#[test]
#[ignore = "requires two physical HIP GPUs visible as devices 0 and 1"]
fn hip_buffers_follow_the_backend_across_threads() {
    // Open on the test thread, allocate and upload on one worker, then transfer and launch on a second worker.
    let gpus = open_hip(&[0, 1]);
    let (gpus, bufs) = thread::spawn(move || {
        let hip = HipProbe::open();
        let bufs = [0, 1].map(|i| {
            gpus[1 - i].mem_info().unwrap(); // A real backend call switches this worker to the other GPU.
            let g = gpus[i].as_ref();
            let b = g.zeros::<f32>(N).unwrap();
            hip.assert_on(&b, i);
            g.put(&values(i), &b, 0).unwrap();
            g.sync().unwrap();
            b
        });
        (gpus, bufs)
    }).join().unwrap();

    thread::spawn(move || {
        let hip = HipProbe::open();
        let (src, dst) = (gpus[0].as_ref(), gpus[1].as_ref());
        dst.mem_info().unwrap();
        let handoff = src.get::<f32>(&bufs[0], 0, N).unwrap();
        assert_eq!(handoff, values(0), "thread 2 readback from GPU 0");
        let input = dst.zeros::<f32>(N).unwrap();
        hip.assert_on(&input, 1);
        dst.put(&handoff, &input, 0).unwrap();
        src.mem_info().unwrap();
        dst.add(bufs[1].addr(), input.addr(), N).unwrap();
        src.mem_info().unwrap();
        let want: Vec<_> = values(1).iter().zip(&handoff).map(|(a, b)| a + b).collect();
        assert_eq!(dst.get::<f32>(&bufs[1], 0, N).unwrap(), want, "GPU 1 kernel after handoff");
        src.mem_info().unwrap();
        drop(input);

        // Reuse GPU 1 after freeing its buffer while GPU 0 was current, then hand the result back to GPU 0.
        let copied = dst.zeros::<f32>(N).unwrap();
        hip.assert_on(&copied, 1);
        dst.dtod(&bufs[1], 0, &copied, 0, copied.len()).unwrap();
        let handoff = dst.get::<f32>(&copied, 0, N).unwrap();
        let back = src.zeros::<f32>(N).unwrap();
        hip.assert_on(&back, 0);
        src.put(&handoff, &back, 0).unwrap();
        dst.mem_info().unwrap();
        src.add(bufs[0].addr(), back.addr(), N).unwrap();
        let want: Vec<_> = values(0).iter().zip(values(1)).map(|(a, b)| 2.0 * a + b).collect();
        assert_eq!(src.get::<f32>(&bufs[0], 0, N).unwrap(), want, "GPU 0 kernel after return handoff");
    }).join().unwrap();
}

const CTX: usize = 64;
const CHUNK: usize = 4;
const PROMPT: [u32; 11] = [3, 1, 2, 4, 7, 1, 2, 5, 7, 6, 1]; // 4 + 4 + 3, enough to cycle the two-buffer pool.
const DECODE: [u32; 2] = [3, 5];

fn with_model(run: impl FnOnce(&Model<'_>)) {
    let path = std::env::temp_dir().join(format!("strata-{}-{:?}-hip-multi.gguf", std::process::id(), thread::current().id()));
    struct Remove(PathBuf);
    impl Drop for Remove { fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); } }
    let file = Remove(path);
    // Head dimension 64 covers the HIP prefill tile's shared-memory opt-in.
    fixture::make_qwen3_layers(&file.0, 0, 3);
    let gguf = Gguf::open(&file.0).unwrap();
    run(&Model::load(&gguf).unwrap());
}

#[test]
fn tiny_split_fixture_runs_without_a_gpu() {
    with_model(|model| {
        assert_eq!((model.cfg.n_layer, model.cfg.head_dim), (3, 64));
        let mut state = State::new(&model.cfg);
        let rows: Vec<_> = PROMPT.into_iter().chain(DECODE).map(|id| model.step(&mut state, id)).collect();
        assert!(rows.iter().all(|r| r.len() == model.cfg.n_vocab && r.iter().all(|v| v.is_finite())));
        assert_ne!(rows[PROMPT.len() - 1], rows[PROMPT.len()]);
    });
}

fn run_model(gm: &mut GpuModel<'_>, pipelined: bool) -> Vec<Vec<f32>> {
    gm.short = 0;
    let switch_to_tail = |gm: &GpuModel<'_>| {
        // GPU 0 (the tail) was just used; prefill/decode begins on GPU 1.
        if pipelined { gm.parts().last().unwrap().gpu.mem_info().unwrap(); }
    };
    switch_to_tail(gm);
    let mut between = 0;
    let first = gm.prefill_with(&PROMPT, &mut |_| { between += 1; Ok(()) }).unwrap();
    // The single card takes three sequential chunks; the split must take the threaded path, not that fallback.
    assert_eq!(between, if pipelined { 0 } else { 2 }, "unexpected prefill path (use STRATA_PF_ADAPT=0 STRATA_PF_PIPE=1)");
    assert!(gm.parts().all(|p| p.pos == PROMPT.len()), "prefill position on each model part");
    let mut logits = vec![first];
    for t in DECODE {
        switch_to_tail(gm);
        logits.push(gm.step(t).unwrap());
    }
    assert!(gm.parts().all(|p| p.pos == PROMPT.len() + DECODE.len()), "decode position on each part");
    logits
}

#[test]
#[ignore = "requires two physical HIP GPUs visible as devices 0 and 1"]
fn hip_model_split_matches_single_gpu() {
    with_model(|model| {
        let want = {
            let gpu = open_hip(&[1]).pop().unwrap();
            let mut single = GpuModel::load(model, gpu, CTX, CHUNK, 0, 0).unwrap();
            run_model(&mut single, false)
        };
        let mut split = GpuModel::load_split_margins(model, open_hip(&[1, 0]), CTX, CHUNK, &[0, 0], Some(&[1., 2.]), 0, 1).unwrap();
        assert_eq!(split.part_layers(), [1, 2]);
        let got = thread::scope(|scope| scope.spawn(move || {
            let hip = HipProbe::open();
            for (part, gpu) in split.parts().zip([1, 0]) { hip.assert_on(&part.gpu.alloc(4096).unwrap(), gpu); }
            run_model(&mut split, true)
        }).join().unwrap());
        assert_eq!(got.len(), want.len());
        for (row, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!((got.len(), want.len()), (model.cfg.n_vocab, model.cfg.n_vocab));
            assert!(want.iter().any(|logit| logit.abs() > 0.01), "degenerate single-GPU logits at row {row}");
            for (token, (&g, &w)) in got.iter().zip(want).enumerate() {
                assert!(g.is_finite() && w.is_finite() && (g - w).abs() <= 1e-4 * (1.0 + w.abs()),
                        "row {row}, token {token}: split {g} vs single GPU {w}");
            }
        }
    });
}
