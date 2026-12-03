import { type Analysis, type LaneRun, type OperatorRun, type Options, readOptions, semanticResult } from './analysis.js';
import { type Capture, type Channel, type Gate, type Kind, type Profile, type Template, type TemplateChannel, kinds, reject } from './contracts.js';
import { Detector, type Peak } from './events.js';
import { assignExchanges, type Exchange } from './exchanges.js';
import { SampleState, correlate, newCounters, type KernelCounters } from './kernel.js';
import { type Coverage, blocks, hash, prepareCapture, type PreparedCapture } from './samples.js';

/**
 * Work actually demanded and actually performed while comparing profiles over
 * one capture. Counts are keyed by the content a computation depends on, never
 * by profile id: two runs that reuse a configuration number but differ in their
 * readings share nothing, and two runs with different numbers but identical
 * bytes share everything they can.
 */
export interface OperatorWork {
  operatorsDemanded: number;
  operatorsComputed: number;
  operatorsReused: number;
  channelFramesDemanded: number;
  channelFramesComputed: number;
  channelFramesReused: number;
  detectorsDemanded: number;
  detectorsComputed: number;
  detectorsReused: number;
  exchangesDemanded: number;
  exchangesComputed: number;
  exchangesReused: number;
}

export interface BudgetStats {
  maxWindowBytes: number;
  requestedBlockSize: number;
  blockSize: number;
  estimatedPeakWindowBytes: number;
  overBudget: boolean;
}

export interface ReuseReport {
  capturePreparations: { demanded: number; computed: number; reused: number };
  budget: BudgetStats;
  totals: OperatorWork;
  profiles: Array<{ profile: string; profileHash: string } & OperatorWork>;
}

export interface GroupedAnalysis {
  analyses: Analysis[];
  report: ReuseReport;
}

interface ProfilePlan {
  profile: Profile;
  index: number;
  profileHash: string;
  channelById: Map<string, Channel>;
  calKey: Map<string, string>;
  rangeKey: Map<string, string>;
  responseKeys: Record<Kind, string[]>;
  templateKey: Record<Kind, string>;
  gateKey: Record<Kind, string>;
}

interface ResponseSpec {
  key: string;
  channel: TemplateChannel;
  cal: Channel;
  calKey: string;
  minCoverage: number;
}

interface BufferedResponse {
  state: Uint8Array;
  score: Float64Array;
  coverage: Float64Array;
}

interface StreamingJob {
  key: string;
  template: Template;
  radius: number;
  responseKeys: string[];
  counters: KernelCounters;
  detector: Detector;
  peaks: Peak[];
  blockCount: number;
}

interface LaneStreamResult {
  blockSize: number;
  overBudget: boolean;
  peakBytes: number;
  runs: Map<string, OperatorRun>;
}

function emptyWork(): OperatorWork {
  return {
    operatorsDemanded: 0,
    operatorsComputed: 0,
    operatorsReused: 0,
    channelFramesDemanded: 0,
    channelFramesComputed: 0,
    channelFramesReused: 0,
    detectorsDemanded: 0,
    detectorsComputed: 0,
    detectorsReused: 0,
    exchangesDemanded: 0,
    exchangesComputed: 0,
    exchangesReused: 0,
  };
}

function addWork(target: OperatorWork, source: OperatorWork): void {
  for (const key of Object.keys(target) as Array<keyof OperatorWork>) {
    target[key] += source[key];
  }
}

function channelCalibrationKey(channel: Channel): string {
  return hash({
    id: channel.id,
    zero: channel.zero,
    gain: channel.gain,
    validMin: channel.validMin,
    validMax: channel.validMax,
  });
}

/** Coverage depends on the valid range only, not on zero or gain. */
function channelRangeKey(channel: Channel): string {
  return hash({ id: channel.id, validMin: channel.validMin, validMax: channel.validMax });
}

function channelResponseKey(calKey: string, channel: TemplateChannel, minCoverage: number): string {
  // Weight participates only in the template combination, never in a single
  // channel correlation, so an edited weight can still share the response.
  return hash({
    calibration: calKey,
    id: channel.id,
    taps: channel.taps,
    polarity: channel.polarity,
    minEnergy: channel.minEnergy,
    minCoverage,
  });
}

function planProfile(profile: Profile, index: number): ProfilePlan {
  const channelById = new Map(profile.channels.map(channel => [channel.id, channel]));
  const calKey = new Map(profile.channels.map(channel => [channel.id, channelCalibrationKey(channel)]));
  const rangeKey = new Map(profile.channels.map(channel => [channel.id, channelRangeKey(channel)]));
  const responseKeys = {} as Record<Kind, string[]>;
  const templateKey = {} as Record<Kind, string>;
  const gateKey = {} as Record<Kind, string>;
  for (const kind of kinds) {
    const template = profile.templates[kind];
    templateKey[kind] = hash(template);
    gateKey[kind] = hash(profile.gates[kind]);
    responseKeys[kind] = template.channels.map(channel =>
      channelResponseKey(calKey.get(channel.id)!, channel, template.minCoverage));
  }
  return {
    profile,
    index,
    profileHash: hash(profile),
    channelById,
    calKey,
    rangeKey,
    responseKeys,
    templateKey,
    gateKey,
  };
}

/**
 * An operator's signal depends on its template, its gate, and the calibration
 * of the channels it reads. Any other edit leaves the operator reusable.
 */
function operatorKey(plan: ProfilePlan, kind: Kind, lane: string): string {
  const template = plan.profile.templates[kind];
  return hash({
    lane,
    kind,
    template: plan.templateKey[kind],
    gate: plan.gateKey[kind],
    channels: template.channels.map(channel => plan.calKey.get(channel.id)),
  });
}

function responseSpecs(plan: ProfilePlan, kind: Kind, byKey: Map<string, ResponseSpec>): ResponseSpec[] {
  const template = plan.profile.templates[kind];
  return template.channels.map((channel, index) => {
    const key = plan.responseKeys[kind][index];
    let spec = byKey.get(key);
    if (!spec) {
      const cal = plan.channelById.get(channel.id)!;
      spec = { key, channel, cal, calKey: plan.calKey.get(channel.id)!, minCoverage: template.minCoverage };
      byKey.set(key, spec);
    }
    return spec;
  });
}

interface RawSlice {
  values: Float64Array;
  present: Uint8Array;
}

interface NormalizedSlice {
  values: Float64Array;
  mask: Uint8Array;
  origin: number;
}

function lowerBound(packets: Capture['packets'], frame: number): number {
  let start = 0;
  let end = packets.length;
  while (start < end) {
    const middle = start + ((end - start) >> 1);
    if (packets[middle].start < frame) {
      start = middle + 1;
    } else {
      end = middle;
    }
  }
  return start;
}

function buildRawSlices(packets: Capture['packets'], channels: Channel[],
                         inputStart: number, inputEnd: number): Map<string, RawSlice> {
  const length = inputEnd - inputStart;
  const slices = new Map<string, RawSlice>();
  for (const channel of channels) {
    slices.set(channel.id, { values: new Float64Array(length), present: new Uint8Array(length) });
  }
  // Packets are sorted by lane and start, so a binary search narrows the ones
  // that can touch this window; a long capture is never rescanned per block.
  // Overlapping retransmissions can start before the window, so step back while
  // the prior packet still reaches into it.
  let first = lowerBound(packets, inputStart);
  while (first > 0 && packets[first - 1].end > inputStart) {
    first--;
  }
  for (let index = first; index < packets.length; index++) {
    const packet = packets[index];
    if (packet.start >= inputEnd) {
      break;
    }
    const from = Math.max(inputStart, packet.start);
    const to = Math.min(inputEnd, packet.end);
    if (from >= to) {
      continue;
    }
    for (const channel of channels) {
      const samples = packet.samples[channel.id];
      if (!samples) {
        continue;
      }
      const slice = slices.get(channel.id)!;
      for (let frame = from; frame < to; frame++) {
        const value = samples[frame - packet.start];
        if (value === null) {
          continue;
        }
        const offset = frame - inputStart;
        if (slice.present[offset] !== 0) {
          if (slice.values[offset] !== value) {
            reject(packet.id, '与现有 ' + channel.id + ' 采样在帧 ' + frame + ' 冲突');
          }
          continue;
        }
        slice.values[offset] = value;
        slice.present[offset] = 1;
      }
    }
  }
  return slices;
}

function normalizeSlice(raw: RawSlice, cal: Channel, origin: number): NormalizedSlice {
  const values = new Float64Array(raw.values.length);
  const mask = new Uint8Array(raw.values.length);
  for (let index = 0; index < raw.values.length; index++) {
    if (raw.present[index] === 0) {
      continue;
    }
    const value = raw.values[index];
    if (value < cal.validMin || value > cal.validMax) {
      mask[index] = 2;
      continue;
    }
    values[index] = (value - cal.zero) * cal.gain;
    mask[index] = 1;
  }
  return { values, mask, origin };
}

function computeResponses(slices: Map<string, NormalizedSlice>, specs: ResponseSpec[],
                          start: number, end: number): Map<string, BufferedResponse> {
  const length = end - start;
  const result = new Map<string, BufferedResponse>();
  for (const spec of specs) {
    if (result.has(spec.key)) {
      continue;
    }
    const input = slices.get(spec.calKey)!;
    const state = new Uint8Array(length);
    const score = new Float64Array(length);
    const coverage = new Float64Array(length);
    for (let offset = 0; offset < length; offset++) {
      const response = correlate(input, start + offset, spec.channel, spec.minCoverage);
      state[offset] = response.state;
      score[offset] = response.score;
      coverage[offset] = response.coverage;
    }
    result.set(spec.key, { state, score, coverage });
  }
  return result;
}

function combineResponses(buffers: BufferedResponse[], template: Template,
                          offset: number, counters: KernelCounters) {
  let weight = 0;
  let weightedScore = 0;
  let weightedCoverage = 0;
  let accepted = 0;
  let missing = 0;
  let support = 0;
  for (let index = 0; index < buffers.length; index++) {
    if (buffers[index].state[offset] === SampleState.Missing) {
      missing++;
    }
    if (buffers[index].state[offset] !== SampleState.Available) {
      continue;
    }
    accepted++;
    support |= 1 << index;
    weightedScore += buffers[index].score[offset] * template.channels[index].weight;
    weightedCoverage += buffers[index].coverage[offset] * template.channels[index].weight;
    weight += template.channels[index].weight;
    counters.acceptedChannelWindows++;
  }
  if (accepted < template.minChannels) {
    const unknown = accepted + missing >= template.minChannels;
    counters[unknown ? 'coverageRejected' : 'flatRejected']++;
    return { state: unknown ? SampleState.Missing : SampleState.Flat, score: 0, coverage: 0, support };
  }
  counters.comparable++;
  return {
    state: SampleState.Available,
    score: weightedScore / weight,
    coverage: weightedCoverage / weight,
    support,
  };
}

interface CoverageAccumulator {
  channel: string;
  cal: Channel;
  valid: number;
  missing: number;
  invalid: number;
  first: number | null;
  last: number | null;
  missingRuns: number;
  invalidRuns: number;
  previous: number;
}

function newCoverage(channel: Channel): CoverageAccumulator {
  return {
    channel: channel.id,
    cal: channel,
    valid: 0,
    missing: 0,
    invalid: 0,
    first: null,
    last: null,
    missingRuns: 0,
    invalidRuns: 0,
    previous: -1,
  };
}

function addCoverage(target: CoverageAccumulator, frame: number, type: number): void {
  if (type === 1) {
    target.valid++;
    target.first ??= frame;
    target.last = frame;
  } else if (type === 2) {
    target.invalid++;
    if (target.previous !== 2) {
      target.invalidRuns++;
    }
  } else {
    target.missing++;
    if (target.previous !== 0) {
      target.missingRuns++;
    }
  }
  target.previous = type;
}

function finishCoverage(target: CoverageAccumulator): Coverage {
  return {
    channel: target.channel,
    valid: target.valid,
    missing: target.missing,
    invalid: target.invalid,
    first: target.first,
    last: target.last,
    missingRuns: target.missingRuns,
    invalidRuns: target.invalidRuns,
  };
}

function laneBlockSize(frames: number, channelCount: number, calCount: number,
                       responseCount: number, jobCount: number, radius: number,
                       options: Options): number {
  const peak = (count: number) => {
    const input = Math.min(frames, count + 2 * radius);
    return input * channelCount * 9
      + calCount * input * 9
      + responseCount * count * 17
      + jobCount * count * 17;
  };
  if (peak(1) > options.maxWindowBytes) {
    reject('maxWindowBytes', '预算无法容纳单帧及模板所需的输入邻域');
  }
  let left = 1;
  let right = Math.max(1, Math.min(frames, options.blockSize));
  while (left < right) {
    const middle = Math.ceil((left + right) / 2);
    if (peak(middle) <= options.maxWindowBytes) {
      left = middle;
    } else {
      right = middle - 1;
    }
  }
  return left;
}

/**
 * Streams every unique operator for one lane through shared response buffers.
 * Responses live only for the current block, so an arbitrary-length capture is
 * never held entirely in memory, even when many profiles share the same work.
 */
function runLane(frames: number, packets: Capture['packets'],
                 channels: Channel[], jobs: StreamingJob[], specsByKey: Map<string, ResponseSpec>,
                 coverageByRange: Map<string, CoverageAccumulator>,
                 options: Options): LaneStreamResult {
  const radius = jobs.length ? Math.max(...jobs.map(job => job.radius)) : 0;
  const calCount = new Set([...specsByKey.values()].map(spec => spec.calKey)).size;
  const responseCount = specsByKey.size;
  const allSpecs = [...specsByKey.values()];
  const blockSize = laneBlockSize(frames, channels.length, calCount, responseCount,
    jobs.length, radius, options);
  const requested = Math.min(frames, options.blockSize);
  const overBudget = blockSize < requested;
  let peakBytes = 0;

  for (const block of blocks(frames, blockSize, radius)) {
    const length = block.end - block.start;
    const inputWidth = block.inputEnd - block.inputStart;
    peakBytes = Math.max(peakBytes, inputWidth * channels.length * 9
      + calCount * inputWidth * 9
      + responseCount * length * 17
      + jobs.length * length * 17);

    const raw = buildRawSlices(packets, channels, block.inputStart, block.inputEnd);
    for (const accumulator of coverageByRange.values()) {
      const slice = raw.get(accumulator.channel)!;
      for (let frame = block.start; frame < block.end; frame++) {
        const offset = frame - block.inputStart;
        const type = slice.present[offset] === 0 ? 0
          : slice.values[offset] < accumulator.cal.validMin
            || slice.values[offset] > accumulator.cal.validMax ? 2 : 1;
        addCoverage(accumulator, frame, type);
      }
    }

    const normalized = new Map<string, NormalizedSlice>();
    for (const spec of allSpecs) {
      if (!normalized.has(spec.calKey)) {
        normalized.set(spec.calKey, normalizeSlice(raw.get(spec.cal.id)!, spec.cal, block.inputStart));
      }
    }
    const responses = computeResponses(normalized, allSpecs, block.start, block.end);

    for (const job of jobs) {
      const tile = {
        start: block.start,
        end: block.end,
        scores: new Float64Array(length),
        coverage: new Float32Array(length),
        support: new Uint32Array(length),
        state: new Uint8Array(length),
      };
      job.counters.positions += length;
      const buffers = job.responseKeys.map(key => responses.get(key)!);
      for (let offset = 0; offset < length; offset++) {
        const combined = combineResponses(buffers, job.template, offset, job.counters);
        tile.scores[offset] = combined.score;
        tile.coverage[offset] = combined.coverage;
        tile.support[offset] = combined.support;
        tile.state[offset] = combined.state;
      }
      job.counters.peakWindowBytes = Math.max(job.counters.peakWindowBytes,
        inputWidth * job.template.channels.length * 9 + length * 17);
      job.detector.consume(tile);
      job.blockCount++;
    }
  }

  const runs = new Map<string, OperatorRun>();
  for (const job of jobs) {
    runs.set(job.key, {
      kernel: job.counters,
      detector: job.detector.finish(frames),
      blockCount: job.blockCount,
      peaks: job.peaks,
    });
  }
  return { blockSize, overBudget, peakBytes, runs };
}

interface PartialLane {
  id: string;
  coverage: Coverage[];
  packets: string[];
  operators: Record<Kind, OperatorRun>;
  exchanges: Exchange[];
}

function buildAnalysis(capture: Capture, prepared: PreparedCapture, plan: ProfilePlan,
                       partials: PartialLane[], options: Options): Analysis {
  const counts: Analysis['counts'] = {
    matched: 0,
    early: 0,
    review: 0,
    'missing-touch': 0,
    'missing-launch': 0,
  };
  let estimatedPeakTileBytes = 0;
  const lanes: LaneRun[] = partials.map(partial => {
    const assigned = new Set<string>();
    for (const exchange of partial.exchanges) {
      counts[exchange.outcome]++;
      if (exchange.touch) {
        assigned.add(exchange.touch);
      }
      if (exchange.launch) {
        assigned.add(exchange.launch);
      }
    }
    const unused: string[] = [];
    for (const kind of kinds) {
      estimatedPeakTileBytes = Math.max(estimatedPeakTileBytes,
        partial.operators[kind].kernel.peakWindowBytes);
      for (const peak of partial.operators[kind].peaks) {
        if (!assigned.has(peak.id)) {
          unused.push(peak.id);
        }
      }
    }
    return {
      id: partial.id,
      coverage: partial.coverage,
      packets: partial.packets,
      operators: partial.operators,
      exchanges: partial.exchanges,
      unused,
    };
  });
  const analysis: Analysis = {
    version: 1,
    meet: capture.meet.id,
    frequency: plan.profile.frequency,
    length: capture.meet.frames,
    profile: plan.profile.id,
    profileHash: plan.profileHash,
    captureHash: prepared.captureHash,
    analysisHash: '',
    duplicatePackets: prepared.duplicates,
    options,
    estimatedPeakTileBytes,
    lanes,
    counts,
  };
  analysis.analysisHash = hash({
    capture: prepared.captureHash,
    profile: plan.profileHash,
    result: semanticResult(lanes),
  });
  return analysis;
}

/**
 * Evaluate several profiles over one capture in a single streaming pass and
 * report how much of the demanded operator work was actually performed.
 *
 * Reuse is keyed by content: a channel response depends on the channel's
 * calibration bytes, template taps, polarity, energy floor and the template's
 * coverage rule; an operator signal on its template and gate; an exchange on
 * the resulting peak sets and pairing rules. Consequently a profile whose
 * number matches but whose readings differ shares nothing, while a profile
 * that only edits a gate, one channel's zero/mask/template, one weight, a
 * timing tolerance, or the capture order retains everything upstream of the
 * edit. In particular, changing only the launch gate never discards the touch
 * signal or the launch channel responses.
 */
export function analyzeProfiles(capture: Capture, profiles: Profile[],
                                rawOptions: Partial<Options> = {}): GroupedAnalysis {
  if (!profiles.length) {
    reject('profiles', '至少需要一套标定');
  }
  const options = readOptions(rawOptions);
  const prepared = prepareCapture(capture);
  const frames = capture.meet.frames;
  const plans = profiles.map((profile, index) => planProfile(profile, index));

  const channelOrder = plans[0].profile.channels.map(channel => channel.id).sort().join(',');
  for (const plan of plans) {
    if (plan.profile.channels.map(channel => channel.id).sort().join(',') !== channelOrder) {
      reject(plan.profile.id, '对照标定的物理通道定义不一致');
    }
  }

  const work = profiles.map(() => emptyWork());
  const partials: PartialLane[][] = profiles.map(() => []);
  const seenOperators = new Set<string>();
  let overBudget = false;
  let peakBytes = 0;
  let blockSize = Math.min(frames, options.blockSize);

  for (const lane of capture.meet.lanes) {
    const lanePackets = prepared.packets.filter(packet => packet.lane === lane.id);
    const channels = plans[0].profile.channels;
    const coverageByRange = new Map<string, CoverageAccumulator>();
    for (const plan of plans) {
      for (const channel of plan.profile.channels) {
        const key = plan.rangeKey.get(channel.id)!;
        if (!coverageByRange.has(key)) {
          coverageByRange.set(key, newCoverage(channel));
        }
      }
    }

    const specsByKey = new Map<string, ResponseSpec>();
    const jobsByKey = new Map<string, StreamingJob>();
    const keysPerProfile: Array<Record<Kind, string>> = [];
    for (const plan of plans) {
      const keys = {} as Record<Kind, string>;
      for (const kind of kinds) {
        const key = operatorKey(plan, kind, lane.id);
        keys[kind] = key;
        if (!jobsByKey.has(key)) {
          const template = plan.profile.templates[kind];
          const specs = responseSpecs(plan, kind, specsByKey);
          const created: StreamingJob = {
            key,
            template,
            radius: Math.max(...template.channels.map(channel => channel.taps.length >> 1)),
            responseKeys: specs.map(spec => spec.key),
            counters: newCounters(),
            detector: new Detector(lane.id, kind, template, plan.profile.gates[kind], peak => {
              if (created.peaks.length >= 20000) {
                reject(lane.id, '事件候选超过本地处理上限');
              }
              created.peaks.push(peak);
            }),
            peaks: [],
            blockCount: 0,
          };
          jobsByKey.set(key, created);
        }
      }
      keysPerProfile.push(keys);
    }

    const streamed = runLane(frames, lanePackets, channels,
      [...jobsByKey.values()], specsByKey, coverageByRange, options);
    blockSize = Math.min(blockSize, streamed.blockSize);
    overBudget ||= streamed.overBudget;
    peakBytes = Math.max(peakBytes, streamed.peakBytes);

    // Attribute reuse in profile order. A key that has already been executed
    // in an earlier profile reuses the whole result; a new operator still shares
    // any channel response an earlier operator already computed.
    const claimedResponses = new Set<string>();
    for (const plan of plans) {
      const entry = work[plan.index];
      for (const kind of kinds) {
        const key = keysPerProfile[plan.index][kind];
        const template = plan.profile.templates[kind];
        const specList = responseSpecs(plan, kind, specsByKey);
        entry.operatorsDemanded++;
        entry.detectorsDemanded++;
        entry.channelFramesDemanded += frames * specList.length;
        for (const spec of specList) {
          if (claimedResponses.has(spec.key)) {
            entry.channelFramesReused += frames;
          } else {
            claimedResponses.add(spec.key);
            entry.channelFramesComputed += frames;
          }
        }
        if (seenOperators.has(key)) {
          entry.operatorsReused++;
          entry.detectorsReused++;
        } else {
          seenOperators.add(key);
          entry.operatorsComputed++;
          entry.detectorsComputed++;
        }
      }
    }

    // Exchange pairing is reusable only when both peak sets and rules agree.
    const exchangeCache = new Map<string, Exchange[]>();
    for (const plan of plans) {
      const entry = work[plan.index];
      const touch = streamed.runs.get(keysPerProfile[plan.index].touch)!;
      const launch = streamed.runs.get(keysPerProfile[plan.index].launch)!;
      entry.exchangesDemanded++;
      const key = hash({
        lane: lane.id,
        windows: lane.finishWindows,
        touch: keysPerProfile[plan.index].touch,
        launch: keysPerProfile[plan.index].launch,
        timing: plan.profile.timing,
        frequency: plan.profile.frequency,
      });
      let exchanges = exchangeCache.get(key);
      if (exchanges) {
        entry.exchangesReused++;
      } else {
        exchanges = assignExchanges(lane.finishWindows, touch.peaks, launch.peaks, plan.profile);
        exchangeCache.set(key, exchanges);
        entry.exchangesComputed++;
      }
      const coverage = plan.profile.channels.map(channel =>
        finishCoverage(coverageByRange.get(plan.rangeKey.get(channel.id)!)!));
      partials[plan.index].push({
        id: lane.id,
        coverage,
        packets: lanePackets.map(packet => packet.id),
        operators: { touch, launch },
        exchanges,
      });
    }
  }

  const totals = emptyWork();
  for (const entry of work) {
    addWork(totals, entry);
  }
  // Reused counters are stated as demanded minus computed so the report
  // always reconciles exactly instead of double-counting.
  for (const entry of [totals, ...work]) {
    entry.operatorsReused = entry.operatorsDemanded - entry.operatorsComputed;
    entry.detectorsReused = entry.detectorsDemanded - entry.detectorsComputed;
    entry.exchangesReused = entry.exchangesDemanded - entry.exchangesComputed;
    entry.channelFramesReused = entry.channelFramesDemanded - entry.channelFramesComputed;
  }

  const analyses = profiles.map((_, index) =>
    buildAnalysis(capture, prepared, plans[index], partials[index], options));
  return {
    analyses,
    report: {
      capturePreparations: {
        demanded: profiles.length,
        computed: 1,
        reused: profiles.length - 1,
      },
      budget: {
        maxWindowBytes: options.maxWindowBytes,
        requestedBlockSize: options.blockSize,
        blockSize,
        estimatedPeakWindowBytes: peakBytes,
        overBudget,
      },
      totals,
      profiles: plans.map((plan, index) => ({
        profile: plan.profile.id,
        profileHash: plan.profileHash,
        ...work[index],
      })),
    },
  };
}
