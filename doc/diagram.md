# SUPer architecture
The encoder architecture has two layers:
1. An orchestrator which operates on the BDN and groups of events (epochs)
2. A pool of workers, each encoding one epoch at a time.

## 1. BDNEncoder
The orchestrator process, or "main".
```
┌─────────────────┐   ┌──────────────────────┐   ┌──────────────────────────────────┐
│   BDN input     │   │  Set-up              │   │  Epoch discovery (EpochFinder)   │
│ XML + PNG files │──▶│ parse BDN, BDVideo,  │──▶│ rough split on time gaps         │
│ (BDNXML)        │   │ Back-end config.     │   │ fine split per gap + window      │
└─────────────────┘   └──────────────────────┘   │ layout (LayoutEngine, padding,   │
                                                 │ greedy/safe split)               │
                                                 │ epoch bounds: min_dts / max_pts  │
                                                 └────────────────┬─────────────────┘
                                                                  │ EpochData[]
                                                                  ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│  Dispatch (_convert_mt, or _convert_single for 1 thread)                         │
│  orchestrator hands one epoch at a time to a free BDNEpochWorker,                │
│  collects results by epoch id, monitors the pool of workers and terminate them.  │
│  Each BDNEpochWorker has a companion worker (TaskableWorker) to parallelize tasks│
└─────┬──────────────────────────┬──────────────────────────┬──────────────────────┘
      ▼                          ▼                          ▼
┌────────────────┐        ┌────────────────┐        ┌────────────────┐
│ BDNEpochWorker │        │ BDNEpochWorker │   ...  │ BDNEpochWorker │   (PART 2,
│ + companion    │        │ + companion    │        │ + companion    │    per epoch)
└───────┬────────┘        └───────┬────────┘        └───────┬────────┘
        ├─────────────────────────┴─────────────────────────┘
        ▼ Epoch (display sets) per epoch id
┌───────────────────────┐   ┌──────────────────────────────┐   ┌─────────────────────┐
│ Composition numbers   │──▶│ Verification                 │──▶│ Output              │
│ make stream continuous│   │ compliance, PTS/DTS rules,   │   │ .SUP and/or         │
│ across epochs         │   │ optional bitrate/buffer test │   │ .PES + .MUI         │
└───────────────────────┘   └──────────────────────────────┘   └─────────────────────┘
```

## 2. BDNEpochWorker 
The worker encoding an epoch provided by the orchestrator. It can have a companion worker to parallelize computationally expensive steps. Tasks with "◆" are executed by both.
```
        EpochData
              │
              ▼
┌─────────────────────────────┐
│ 1. Event pre-processing     │  merge identical back-to-back events,
│    (EpochEncode.preprocess) │  add periodic refreshes (redraw_period)
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│ 2. Object discovery  ◆      │  per window, event by event: SSIM/edge tree
│    (WindowsObjectDetector)  │  analysis → ProspectiveObjects (lifetime,
│    window 1 here,           │  visibility mask, boxes)
│    window 2 on companion    │
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│ 3. Display set nodes        │  one node per display update
│    (create_displaysets_     │  both from displayed objects,
│     nodes)                  │  or screen wipes.
└──────────────┬──────────────┘
               ▼
┌──────────────────────────────────────────────────────────────────┐
│ 4. Stream shaping (shape_stream)                                 │
│    buffer slots per window ─▶ decode-time margins & forced       │
│    (get_buffer_slots)          acquisitions (find_acqs)          │
│         ─▶ acquisition decisions: bbox growth vs slot, margins,  │
│            quality_factor / drought, refresh_rate                │
│         ─▶ move object definitions earlier (shift_forward_       │
│            overlay, 2 windows)                                   │
└──────────────┬───────────────────────────────────────────────────┘
               ▼
┌──────────────────────────────────────────────────────────────────┐
│ 5. Stream filtering                                              │
│    filter_events: drop / downgrade colliding events, normal-case │
│      refreshes, epoch-start squeeze                              │
│    align_palette_updates (overlaps), insert acquisitions after   │
│      palette effects, buffer plan check (assert_planned_stream)  │
│    extended visibilities of objects to avoid blinking displays   │
└──────────────┬───────────────────────────────────────────────────┘
               ▼
┌─────────────────────────────┐
│ 6. Bytestream planning      │  Organise events as chains with a
│    (roll_nodes,             │  parent: acquisition + palette
│     _plan_bytestream)       │  updates and normal cases. Repeat.
└──────────────┬──────────────┘
               ▼
┌──────────────────────────────────────────────────────────────────┐
│ 7. Asset encoding (_encode_assets)  ◆                            │
│    all chains are encoded by primary and companion worker.       │
│    per chain: image chain ─▶ per-frame quantization ─▶ colour    │
│    sequence solve & remap ─▶ palettes (YCbCr) + bitmaps cropped  │
│    to slots ─▶ Output:                                           │
│     Presentation Graphics assets (objects in composition order)  │
└──────────────┬───────────────────────────────────────────────────┘
               ▼
┌──────────────────────────────────────────────────────────────────┐
│ 8. Bytestream generation (_generate_bytestream) — commit assets  │
│    and simulate a decoder for resources management: buffer slots,│
│    RLE of ODSes (register_object), palette IDs & PDS differences,│
│    kept objects in normal cases, repeated display sets,          │
│    screen wipes, exact PTS/DTS per segment                       │
└──────────────┬───────────────────────────────────────────────────┘
               ▼
┌─────────────────────────────┐
│ 9. Plan vs stream check     │  Verify that the final buffer usage
│    (assert_plan_vs_stream)  │  of the simulated decoder is within
└──────────────┬──────────────┘  the expected value.
               ▼
             Epoch ──▶ back to the orchestrator (PART 1)
```
