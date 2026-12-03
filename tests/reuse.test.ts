import assert from 'node:assert/strict';
import test from 'node:test';
import { analyze, semanticResult, type Options } from '../src/analysis.js';
import { perLaneErrors, sweep } from '../src/calibration.js';
import { parseProfile } from '../src/contracts.js';
import { analyzeProfiles } from '../src/group.js';
import { synthProfile, syntheticMeet } from '../src/synthetic.js';

function variants() {
  const base = synthProfile();
  const { capture, references } = syntheticMeet(base);
  const touch = base.templates.touch;
  const aux = touch.channels[1];
  const clone = (id: string, edit: Record<string, unknown>) => parseProfile({ ...base, id, ...edit });
  const profiles = [
    base,
    clone('early-liberal', { timing: { ...base.timing, earlyTolerance: 12 } }),
    clone('touch-wider-gate', { gates: { ...base.gates, touch: { ...base.gates.touch, exit: .5 } } }),
    clone('aux-wider-range', {
      channels: base.channels.map(channel =>
        channel.id === 'aux' ? { ...channel, validMin: 0, validMax: 1000 } : channel),
    }),
    clone('aux-zero-shift', {
      channels: base.channels.map(channel =>
        channel.id === 'aux' ? { ...channel, zero: -4 } : channel),
    }),
    clone('aux-new-template', {
      templates: {
        ...base.templates,
        touch: { ...touch, channels: [touch.channels[0], { ...aux, taps: [1, 1, 2, 4, 2, 1, 1] }] },
      },
    }),
  ];
  return { base, capture, references, profiles };
}

test('grouped comparison matches a standalone run for every profile and budget', () => {
  const { capture, profiles } = variants();
  for (const options of [{}, { blockSize: 19 },
                         { blockSize: 170, maxWindowBytes: 900 } satisfies Partial<Options>]) {
    const grouped = analyzeProfiles(capture, profiles, options);
    assert.equal(grouped.analyses.length, profiles.length);
    for (const [index, analysis] of grouped.analyses.entries()) {
      const solo = analyze(capture, profiles[index], options);
      assert.equal(analysis.analysisHash, solo.analysisHash);
      assert.equal(analysis.profileHash, solo.profileHash);
      assert.equal(analysis.captureHash, solo.captureHash);
      assert.deepEqual(analysis.counts, solo.counts);
      assert.deepEqual(analysis.duplicatePackets, solo.duplicatePackets);
      assert.deepEqual(semanticResult(analysis.lanes), semanticResult(solo.lanes));
    }
  }
});

test('reuse keeps unaffected work and recomputes the edited channel only', () => {
  const { capture, profiles } = variants();
  const grouped = analyzeProfiles(capture, profiles, {});
  const byName = new Map(grouped.report.profiles.map(entry => [entry.profile, entry]));
  const base = byName.get('relay-default')!;
  const early = byName.get('early-liberal')!;
  assert.equal(base.operatorsComputed, 4);
  assert.equal(early.operatorsComputed, 0);
  assert.equal(early.operatorsReused, 4);
  assert.equal(early.exchangesComputed, 2);
  const gate = byName.get('touch-wider-gate')!;
  assert.equal(gate.operatorsComputed, 2);
  assert.equal(gate.operatorsReused, 2);
  assert.equal(gate.channelFramesComputed, 0);
  for (const name of ['aux-wider-range', 'aux-zero-shift']) {
    const entry = byName.get(name)!;
    // The aux channel is shared by both templates, so both owners must redo it;
    // the pad and block responses remain reusable.
    assert.equal(entry.channelFramesReused, entry.channelFramesDemanded / 2,
      name + ' retains exactly the untouched channel');
    assert.ok(entry.channelFramesComputed > 0);
  }
  const retemplated = byName.get('aux-new-template')!;
  assert.ok(retemplated.channelFramesComputed < retemplated.channelFramesDemanded);
  assert.ok(retemplated.channelFramesReused > 0);
  assert.equal(grouped.report.totals.channelFramesReused,
    grouped.report.totals.channelFramesDemanded - grouped.report.totals.channelFramesComputed);
  assert.equal(grouped.report.totals.operatorsReused,
    grouped.report.totals.operatorsDemanded - grouped.report.totals.operatorsComputed);
});

test('a matching configuration number does not imply shared readings', () => {
  const base = synthProfile();
  const { capture } = syntheticMeet(base);
  const sharedName = parseProfile({ ...base, id: base.id,
    gates: { ...base.gates, launch: { ...base.gates.launch, enter: 0.9 } } });
  const grouped = analyzeProfiles(capture, [base, sharedName], {});
  assert.ok(grouped.report.profiles[1].operatorsComputed >= 2,
    'the launch gate edit cannot reuse the launch operator');
  const differentName = parseProfile({ ...base, id: 'renumbered' });
  const identical = analyzeProfiles(capture, [base, differentName], {});
  assert.equal(identical.report.profiles[1].operatorsReused, 4,
    'identical bytes share even with a different number');
});

test('a gate-only edit never discards the untouched operator', () => {
  const base = synthProfile();
  const { capture } = syntheticMeet(base);
  const gateOnly = parseProfile({ ...base, id: 'launch-gate',
    gates: { ...base.gates, launch: { ...base.gates.launch, enter: 0.95 } } });
  const grouped = analyzeProfiles(capture, [base, gateOnly], {});
  const entries = grouped.report.profiles;
  assert.equal(entries[1].operatorsReused, 2, 'touch peak set is reused');
  assert.equal(entries[1].channelFramesReused, entries[1].channelFramesDemanded);
  assert.ok(entries[1].exchangesComputed === 2);
});

test('a tight budget streams the shared work without changing any evidence', () => {
  const { capture, profiles } = variants();
  const roomy = analyzeProfiles(capture, profiles, {});
  const tight = analyzeProfiles(capture, profiles, { blockSize: 170, maxWindowBytes: 1400 });
  assert.equal(tight.report.budget.overBudget, true);
  assert.ok(tight.report.budget.blockSize < 170);
  assert.ok(tight.report.budget.estimatedPeakWindowBytes <= 1400);
  assert.ok(roomy.report.budget.estimatedPeakWindowBytes > 1400);
  for (const [index, analysis] of tight.analyses.entries()) {
    assert.equal(analysis.analysisHash, roomy.analyses[index].analysisHash);
    assert.deepEqual(semanticResult(analysis.lanes), semanticResult(roomy.analyses[index].lanes));
  }
  assert.throws(() => analyzeProfiles(capture, profiles, { maxWindowBytes: 100 }),
    /预算无法容纳/);
});

test('statistics may move with budget and order while recommendation stays fixed', () => {
  const { capture, references, profiles } = variants();
  const forward = sweep(capture, profiles, references, 0, {});
  const backward = sweep(capture, [...profiles].reverse(), references, 0, {});
  assert.equal(forward.selectedProfile, backward.selectedProfile);
  for (const profile of profiles) {
    const a = forward.trials.find(trial => trial.profile === profile.id)!;
    const b = backward.trials.find(trial => trial.profile === profile.id)!;
    assert.equal(a.profileHash, b.profileHash);
    assert.equal(a.reportHash, b.reportHash);
    assert.deepEqual(a.quality, b.quality);
    assert.deepEqual(perLaneErrors(a.quality), perLaneErrors(b.quality));
    assert.deepEqual(a.changes, b.changes);
  }
  const tight = sweep(capture, profiles, references, 0, { blockSize: 170, maxWindowBytes: 1400 });
  assert.deepEqual(tight.reuse.totals.operatorsComputed, forward.reuse.totals.operatorsComputed);
  assert.equal(tight.selectedProfile, forward.selectedProfile);
  assert.ok(forward.reuse.totals.channelFramesReused > 0);
});
