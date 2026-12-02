# Architecture
The encoder is designed according to the decoder constraints. To document the architecture properly, the HDMV PGS decoder model is introduced first.

## Decoder

Here is a scheme of the HDMV PGS decoder model:
```
                                                                                                    Video plane
                                                                                                    ─────────────────────┐
                │ Decoder                                                       ┌────────────────┐                       │
                │                                                               │  Shadow plane  │                       │
                │                                                            ┌──┴─────────────┐  │                       │
                │                                                            │ Graphics plane │  │                       │
┌─────────────┐ │    ┌────────────┐   ┌──────────────┐Rd ┌───────────────┐Rc │                │  │      ┌───────┐        ▼
│  Transport  ├─────►│  RX Buffer ├──►│   Graphics   │──►│ Object buffer ├──►│                │  │      │       │                Output
│Packet buffer│ │    │   1  MiB   │   │    Decoder   │   │    4  MiB     │   │                │  │─────►│ 8-bit ├────► Blend  ─────►
└─────────────┘ │    └────────────┘   └───────┬──────┘   └───────▲───────┘   │                │  │      │ CLUT  │       planes
                │                             │                  │           │                ├──┘      │       │
                │                      ┌──────▼───────┐   ┌──────┴──────┐    │                │         └───▲───┘        ▲
                │                      │ Composition  │   │ Composition │    └───────▲────────┘             │            │
                │                      │    Buffer    ├──►│ Controller  │────────────┴──────────────────────┘            │
                                       └──────────────┘   └─────────────┘                                                │
                                                                                                    Interactive plane    │
                                                                                                   ──────────────────────┘
```

HDMV Graphics segments are encapsulated in PES packets and carried in one or more MPEG-TS transport packets. The PES payload of a graphic segment is obtained by combining the MPEG transport packets in the "RX Buffer" (coded data buffer). The Graphics Decoder removes a full segment at once at its specified decoding timestamp.
- Object data are processed by the graphics decoder itself. The decoder decodes the bitmap at the pixel output rate Rd of 16e6 pixels per second.
- Palette, composition and overlay information is conveyed to the composition buffer, and processed by the composition controller.

Based on the composition information (windows, object references), the composition controller composes each window onto the shadow graphics plane. Object data is copied from the buffer at the composition rate Rc of 32e6 pixels per second. Once the composition is done, at the presentation timestamp, the controller swaps the graphics and shadow planes and sets the target palette in the Color Look-up Table (CLUT).

If the current composition merely specifies a palette update, only the CLUT is updated with the specified palette data: the planes are not swapped.

### Definition of a Window
A window is a rectangular area of the graphics plane where objects may be composited. At most two windows can be defined concurrently.

```
      ┌───────────────────────────────────────────────────┐
      │  Graphics plane                    ┌───────────┐  │
      │                                    │ window 1  │  │
      │                                    │           │  │
      │                                    └───────────┘  │
      │                                                   │
      │                                                   │
      │                                                   │
      │                                                   │
      │     ┌───────────────────────────────────────┐     │
      │     │ window 0                              │     │
      │     └───────────────────────────────────────┘     │
      └───────────────────────────────────────────────────┘
```
Presentation graphics can only be displayed within a given window. Any pixel outside of the windows is not addressable. 

### Definition of a Display Set
A display set is a group of graphic segments that defines a single update of the display.

A display set carries up to four different types of segments. Only the PCS and the END segment are mandatory; the others may or may not be carried in a display set.
- Exactly one Presentation Composition Segment (PCS): introduces the display context and instructions to the decoder.
- One Window Definition Segment (WDS): defines the window(s) to compose.
- One or more Palette Definition Segments (PDS): define or update palette entries.
- One or more Object Definition Segments (ODS): carry the RLE bitmap data for decoding.
- Exactly one END segment, which signals to the decoder that it has all of the data to achieve the target display update.

### Definition of an Epoch
An epoch is a continuous set of graphic segments within which different objects can be presented seamlessly, without visible disruption.
Within an epoch, the window(s) shall never change, and buffer allocations persist until the next epoch start.

- An epoch contains one or more display sets.
- The payload of the WDS segment shall never change.
- The sum of the area of every unique `object_id` introduced in the epoch shall never exceed 4 MiB, and the number of objects shall never exceed 64.

### Object Buffer
The Object Buffer operates with a sticky allocation scheme. Incoming data specifies an object ID and a target size (bitmap shape). Once a slot is allocated, the allocation remains until the next epoch start. Identically sized bitmaps can reuse prior allocations.
Up to 64 uniquely identified allocations may exist.

```
                                                       
  ┌───────────────────────────┌──────────────────────┐ 
  │                           │                      │ 
  │ slot 0, WxH               │ slot 1, AxB          │ 
  │                           │                      │ 
  ┌────────────────────────────────────┌─────────────┐ 
  │                                    │             │ 
  │ slot 9, CxD                        │ slot 2,     │ 
  │                                    │        ExF  │ 
  ┌───────────────────────────┐────────└─────────────┘ 
  │                           │                      │ 
  │ slot 50, WxH              │                      │ 
  │                           │                      │ 
  └───────────────────────────┘                      │ 
  │                                                  │ 
  │              4 MiB object buffer                 │ 
  └──────────────────────────────────────────────────┘ 
```

### RX Buffer (Coded Data Buffer)
A 1 MiB buffer to store incoming PES segments. The sum of segments decoded at a given DTS shall never exceed 1 MiB.

### Graphics Decoder
An independent processing unit that decodes the run-length-encoded bitmaps and stores the output directly in the object buffer. The graphics decoder outputs the data to the specified memory slot, based on the "object identifier".

### Composition Object
A composition object specifies what to render and how to overlay it onto the graphics plane. It thereby holds references to both the object to display (the object ID), and the target window. The composition object also carries the coordinates of the object.

Up to 2 composition objects can be specified per display update.
- Both composition objects can target the same window.
- Both composition objects can refer to the same object in the buffer.
- All composition objects within a display update share the same palette.

### Composition Controller
An independent processing unit that composes a plane, configures the output palette, and swaps the visible and working (shadow) planes based on the composition and display information. The composition controller always composes all of the specified windows.

The Composition Controller operates independently from the Graphics Decoder. However, the Graphics Decoder shall not perform a decoding operation that overwrites an object referenced by a composition object of an ongoing display update.

At most 8 unique display updates can be buffered in advance.

```
                                                                                  ┌─────────────────────────────────────┐
                                                                                  │            Graphics Plane           │
                                                                                  │                                     │
                                 ┌────────────────────────────────┐               │                                     │
                     Writing     │                                │               │                                     │
                        ┌───────►│ object 0                       │               │                                     │
 ┌──────────────┐       │        │                                │               │    ┌───────────────────────┐        │
 │  Graphics    │       │        ┌──────────────┬─────────────────┤   Copying     │    │ window                │        │
 │     Decoder  ├───────┘        │              │                 │               │    │                       │        │
 └──────────────┘                │ object 1     │ object 2     ───┼─────┬─────────┼────┼───►                   │        │
                                 │              │                 │     │         │    │                       │        │
                                 ┌──────────────┴─────────────────┤     │         │    │                       │        │
                                 │                                │     │         │    └───────────────────────┘        │
                                 │       4 MiB object buffer      │     │         │                                     │
                                 └────────────────────────────────┘     │         └─────────────────────────────────────┘
                                                                        │
                                                             ┌──────────┴─────────┐
                                                             │  Composition       │
                                                             │       Controller   │
                                                             └────────────────────┘
```

### Decoder states
The decoder is entirely controlled by the datastream. The encoder is thereby fully responsible for its proper management. The composition state, carried in each display set, defines what a decoder may do, or be able to do, given its state.

#### Reset (Epoch Start)
The decoder is reset at every epoch start:
- Both planes are cleared (made fully transparent).
- The object buffer loses all prior allocations.
- Palettes are erased.

#### Ongoing epoch
- Buffer allocations are made whenever a new slot is introduced in the epoch, and these allocations remain.
- The palettes accumulate the defined entries. New palette information only needs to specify the difference.

#### Acquisition Point
A marker in the stream: a decoder can start to decode the graphics stream from that point onward. The stream shall not refer to data provided prior to the said Acquisition Point. A decoder is free to flush the palettes and the bitmaps whenever it sees the flag, as that data shall no longer be accessed. Buffer allocations are not erased.

#### Normal Case
A standard display update that generally only defines the difference from prior display sets. A decoder looking to catch up on an ongoing datastream cannot start decoding from such a display set.

### Decoder timing
The decoder times its operations on the MPEG-TS 90 kHz clock. The duration of a decoding or composition operation, in 90 kHz ticks, is the number of pixels times 90000, divided by the respective rate ($R_d$ or $R_c$). Any fractional remainder is rounded up. As the decoder and composition controller are independent, their operations are parallelized. The total decoding and overlaying time, whenever dealing with two windows, is thereby not always the sum of all durations.

#### MPEG-TS Memo
The HDMV PGS decoder consumes PES (Packetized Elementary Streams) packets based on the timestamps carried in the PES header. Each segment type (PCS, WDS, PDS, ODS, END) gives the decoder a task. Some tasks take time to execute, so the DTS of the next segment must leave enough time for them. Other segments merely register an action that is triggered at their specified PTS.

##### PTS
The Presentation Timestamp is not monotonic in an HDMV PG stream, as each segment's PTS carries a different meaning. The PTS timeline of a given segment type is guaranteed to be monotonic nonetheless.

- PCS: gives the presentation timestamp of a change in the display.
- WDS: gives the deadline at which the decoder must start to compose the graphics plane.
- PDS: indicates when a palette shall be stored in the decoder.
- ODS: indicates the time when an object is ready to be accessed in the object buffer.
- END: merely signals the availability of the decoder.

##### DTS
The Decoding Timestamp is monotonic across the display sets of an HDMV PG stream:
- PCS, WDS: give the time at which a display set starts to enter the decoder.
- ODS: gives the timestamp at which decoding may start.
- PDS, END: decoded instantly (their DTS equals their PTS).

#### General principle

For every incoming display set, the decoder must first clear the display area. This depends on its current state and the flags in the said display set. The duration to clear the display is denoted $W_d$, and defined as follows:

$$
W_d = \left \lceil{\frac{90000\cdot N_{\text{pixels}}}{R_c}}\right \rceil
$$

where $N_{\text{pixels}}$ is defined as the number of pixels that need to be erased.

$$
N_{\text{pixels}} = \begin{cases}
 \text{The graphics plane size} &\text{at the Epoch Start}\\
 \sum_{k=0}^{n_{\text{windows}}-1} E(\text{window}_k)= \sum_{k=0}^{n_{\text{windows}}-1}\begin{cases}\text{Area}(\text{window}_{k})&\text{if }\text{window}_k\text{ is empty}\\
0 &\text{else}\end{cases}&\text{else}\\
\end{cases}
$$

The decoding time of a display set is driven by the number of pixels to decode, given all of the objects defined therein.

$$
D_{\text{tot}} = \sum_{k=0}^{n_{\text{objects}}-1} D_{k} = \sum_{k=0}^{n_{\text{objects}}-1} \left \lceil{\frac{90000\cdot \text{Size}(\text{object}_{k})}{R_{d}}}\right \rceil
$$

The composition of a window starts once both of the following are complete:
- Clearing of the display area ($W_d$).
- Decoding of all objects referenced by the composition objects targeting that window.

$$
\text{Composition}(\text{window}_k) = C_k = \begin{cases}
\left \lceil{\frac{90000\cdot \text{Area}(\text{window}_k)}{R_c}}\right \rceil
&\text{if }\text{window}_k\text{ is assigned}\\
0 &\text{else}\\
\end{cases}
$$

The graphics decoder completes the decoding of a display set before the composition controller finishes the composition. We can additionally define $DTS_{\text{end}}$, the time at which the graphics decoder can start to decode the data of the subsequent display set:

$$
DTS_{\text{end}} = DTS + D_{\text{tot}} < PTS
$$

Given all of these, the latest possible decoding time of a display set, denoted DTS, can be derived from its presentation timestamp (PTS) via:

$$
DTS \le PTS - \text{decoding duration}
$$

The decoding duration is affected by the parallelized operation of the graphics decoder and composition controller. That non-linearity appears in the unspecified function $f$ below:

$$
\text{decoding duration} = \max\left(f\left(W_d, \sum_{k=0}^{n_{\text{objects}}-1}D_{k}\right), D_{\text{tot}}\right) + C_{\text{last referenced window}}
$$

Thanks to the decoder constraints of a maximum of two composition objects, we can define $f$:

$$
f = \max(W_d, D_0) + \begin{cases}C_{0_{i}} &\text{if }D_0\text{ is the only object assigned to }\text{window}_i\\
0 &\text{else}\end{cases}
$$

- If both objects are assigned to the same window, $C_{0_{i}}$ is zero, while $C_{\text{last referenced window}}$ is not.
- If both objects were decoded in prior display sets and are to be reused as is, then the decoding duration is merely the sum of the clear and composition time.
- If a display set defines two compositions with two objects, decodes a new one for one of the objects, and reuses an existing object from the buffer, then the reused object shall appear last in the composition list, and the decoding time $D$ associated with that specific object is zero.

For a palette-only display update:

$$
DTS < PTS\text{ , in general: } DTS = PTS - \sum_{k=0}^{n_{\text{windows}}-1} C_{k}
$$

In general, it is recommended to set the decoding duration of a palette-only display update to the time required to compose both windows.

Lastly:
- Some decoding timestamps are shifted by a tick to avoid certain segments having a PTS equal to their DTS, a forbidden case according to the ITU-T H.222.0 standard.
- The DTS shall not precede the PTS by more than one second:

$$
PTS - 90000 < DTS \le PTS - \text{decoding duration}
$$



## Encoder
The encoder is a chain of closed-loop units. Each unit performs at least a single pass on the events that compose the epoch. Some blocks may perform numerous passes for optimality.

### Epoch definition
This is a two-pass analysis process to identify groups of contiguous events that compose an epoch, given the codec constraints. The purpose is to find the smallest possible composition area for every epoch. The code aggressively searches for epochs, as long epochs have drawbacks.

The first pass is high-level, single-threaded, and merely uses the XML metadata. The end goal is to identify groups of events close together. The second pass is refined and multi-threaded. Each thread is assigned a group:
- The algorithm combines the alpha layer of every event (in reverse order).
- For every feasible time gap between two events, a brute force search is performed to find the optimal layout.
    - Given the result, a worst-case decoding time can be estimated.
    - If the time gap between those two events is sufficient, an epoch is defined.

The process then restarts with the remaining events. All epoch definitions are ready when all of the groups have been processed by the threads.

At the end of this process, we have a list of epochs with:
- A set of events that make up the epoch.
- One or two windows, which are fixed for the entire epoch (the composition layout).
- Hard minimum decoding and maximum presentation timestamps that may be used by the encoder to further optimize the datastream.

From there on, each epoch is encoded independently.

### Object detection
To detect the continuous display of a graphic, or of sufficiently similar graphics across numerous display updates, the object detection logic stacks the displayed content of each window. Based on two SSIM measures between the prior grayscale presentations and the current display, the object detector decides whether the new display is a new object or a continuation of the current one. This process is done in a single pass for all of the windows of the epoch. The output is a minimal list of objects (prospective objects) that should be carried in the datastream to achieve a somewhat sensible output given the input. Each prospective object is associated with a given window.

As a future improvement, the process shall be performed a second time for sections of the stream where only one window is in use, to use two composition objects within the same window. The code base has a rough skeleton for this, but it's not finished and thereby not enabled.

### Stream shaping
Based on the events, a list of display updates ("DSNode") is created. These nodes get references to the prospective objects that they should have on display. A node has sufficient datastream context to provide approximate or exact decoding and presentation timestamps.

To avoid buffer management complexities, SUPer sizes every object displayed within a given window to the largest width and height displayed in that window during the epoch (at least 8x8 pixels). Given that fixed size, the best object placement is determined to minimize the number of forced display refreshes. The rest of the shaping depends on the user settings.
By that point, each node returns exact timestamps:
- Time at which the decoding starts.
- Time at which the decoding ends.
- Time at which the node shall be displayed.

Stream shaping is a multi-pass process, where the datastream is iteratively built given the detected objects, the "buffer slots", and the event timings:
- Find all key display updates.
- Amend the list of display updates based on the specified user settings and the events timeline.

#### Events filtering
Given the exact decoding timestamps (start & end), short-duration nodes that prevent the display of long-standing ones are dropped to achieve a strictly monotonic decoding timeline. Concurrently, the encoder tries to see if a node can comply with the decoding timeline if it is defined as a difference from the prior displays. Filtering the timeline is done via backtracking and a variable-sized window that does both lookahead and retrospection. The last step is to perform psychovisual optimizations based on the encoded timeline of events.

To meet the decoding constraints, the encoder may shift the decoding timestamps of a few display sets:
- Display sets with compressed bitmaps can only be decoded earlier than intended.
- Display sets that merely convey a palette change may have an arbitrary decoding time. It shall only precede the presentation of the palette.

Each node has definitive timestamps, composition states, and objects at the end of that process.

#### Encoding
The bytestream of an epoch is generated in three steps:
- Planning: the nodes are grouped into display chains, each being an acquisition followed by its palette updates, or a normal case object redefinition.
- Asset encoding: the bitmaps and palette sequences of every display chain are quantized and solved. This work is shared between the epoch worker and its companion worker.
- Commit, in two nested loops: the outer loop generates the Acquisition Point display sets (or the Epoch Start for the first display set), and the inner loop generates the Normal Case display sets that follow, which define the difference from a base display.

While encoding, a dummy decoder with resources is simulated. Each referenced element (buffer slots, palettes) that shall be reserved for a period of time is obtained through that dummy model. If the preceding steps were done incorrectly, the encoder would run out of resources and the bytestream generation would fail. The encoding step is thereby self-verifying.
