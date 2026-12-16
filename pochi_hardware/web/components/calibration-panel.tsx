"use client";
import { ArrowLeft, ArrowRight, Power, Save } from 'lucide-react';
import { useEffect, useState } from 'react';
import { Button } from '@/components/ui/button';

export type CalibrationState = {
  phase: string; active: boolean; trimDeg: number[]; offsetDeg: number[];
  savedAt: string | null; sampleCount: number; requiredSamples: number; error: string;
  kp: number; kd: number; targetRateDegS: number; estimatedTorqueLimitNm: number;
};
export const EMPTY_CALIBRATION: CalibrationState = {
  phase: 'idle', active: false, trimDeg: Array(12).fill(0), offsetDeg: Array(12).fill(0),
  savedAt: null, sampleCount: 0, requiredSamples: 30, error: '',
  kp: 14, kd: .5, targetRateDegS: 10, estimatedTorqueLimitNm: 3,
};
type Motor = { id: number; leg: string; label: string; joint: string; positionDeg: number | null; torqueEnabled: boolean };
const PHASES: Record<string, string> = {
  idle: '待機中', arming: '現在姿勢でトルクON中', extending: 'ゆっくり下向きに伸ばしています',
  adjusting: '矢印で調整できます', capturing: '静止した実測角を採取中',
  saving: 'トルクOFFを確認して保存中', saved: 'ゼロ点を保存しました · トルクOFF',
  stopped: '停止しました · 再開には開始ボタンが必要です', error: '停止しました',
};
const LEGS = [['front_left', '左前 FL'], ['front_right', '右前 FR'],
              ['rear_left', '左後 RL'], ['rear_right', '右後 RR']];
const JOINT_NAMES: Record<string, string> = { hip: '股関節（横）', thigh: '太もも', calf: '膝' };

export function CalibrationPanel({ calibration, motors, canStart, connected, send, onClose, controlError }: {
  calibration: CalibrationState; motors: Motor[]; canStart: boolean; connected: boolean;
  send: (message: object) => void; onClose: () => void; controlError: string;
}) {
  const [supported, setSupported] = useState(false);
  const [aligned, setAligned] = useState(false);
  const [step, setStep] = useState(.5);
  const adjustable = connected && calibration.phase === 'adjusting';
  useEffect(() => {
    if (!calibration.active || !connected) return;
    const timer = setInterval(() => send({ type: 'calibrationHeartbeat' }), 200);
    return () => clearInterval(timer);
  }, [calibration.active, connected, send]);
  const nudge = (motorId: number, direction: number) => {
    setAligned(false);
    send({ type: 'calibrationNudge', motorId, direction, stepDeg: step });
  };
  return <section className="calibration-panel" aria-label="脚のキャリブレーション">
    <div className="calibration-heading">
      <div><span className="eyebrow">JOINT ZERO CALIBRATION</span><h2>脚のゼロ点を合わせる</h2></div>
      <Button variant="outline" disabled={calibration.active} onClick={onClose}>閉じる</Button>
    </div>
    <p>胴体を支え、足を床から離して操作してください。現在姿勢でトルクを入れてから、全脚をゆっくり0°へ伸ばします。</p>
    <div className="calibration-controls">
      <label className="calibration-check"><input type="checkbox" checked={supported} disabled={calibration.active}
        onChange={event => setSupported(event.target.checked)} />胴体を支持し、足が床から離れています</label>
      <Button disabled={!canStart || !supported || calibration.active} onClick={() => {
        setAligned(false); send({ type: 'calibrationStart', bodySupported: supported });
      }}><Power />開始：ゆっくり伸ばす</Button>
      <Button variant="destructive" disabled={!connected || !calibration.active}
        onClick={() => send({ type: 'torque', enabled: false })}><Power />停止・トルクOFF</Button>
      <label className="calibration-step">調整幅 <select value={step} onChange={event => setStep(Number(event.target.value))}>
        {[.1, .5, 1].map(value => <option key={value} value={value}>{value}° / 回</option>)}
      </select></label>
    </div>
    <output className="calibration-status">
      <strong>{PHASES[calibration.phase] ?? calibration.phase}</strong>
      {calibration.phase === 'capturing' && <span>{calibration.sampleCount} / {calibration.requiredSamples}</span>}
      <span>ゲイン {calibration.kp} / {calibration.kd} · 最大 {calibration.targetRateDegS}°/秒 · 推定PD上限 {calibration.estimatedTorqueLimitNm} Nm</span>
    </output>
    <div className="calibration-legs">
      {LEGS.map(([leg, title]) => <div className="calibration-leg" key={leg}>
        <h3>{title}</h3>
        {['hip', 'thigh', 'calf'].map(joint => {
          const motor = motors.find(item => item.leg === leg && item.joint === joint);
          if (!motor) return null;
          return <div className="calibration-joint" key={motor.id}>
            <div><strong>{JOINT_NAMES[joint]}</strong><span>CAN {motor.id} · 実測 {motor.positionDeg === null ? '—' : motor.positionDeg.toFixed(2)}°</span></div>
            <div className="calibration-nudge">
              <Button size="icon" variant="outline" disabled={!adjustable || !motor.torqueEnabled}
                aria-label={`${title} ${JOINT_NAMES[joint]} 角度を減らす`} onClick={() => nudge(motor.id, -1)}><ArrowLeft /></Button>
              <strong>{(calibration.trimDeg[motor.id] ?? 0).toFixed(1)}°</strong>
              <Button size="icon" variant="outline" disabled={!adjustable || !motor.torqueEnabled}
                aria-label={`${title} ${JOINT_NAMES[joint]} 角度を増やす`} onClick={() => nudge(motor.id, 1)}><ArrowRight /></Button>
            </div>
            <small>保存済み補正 {(calibration.offsetDeg[motor.id] ?? 0).toFixed(2)}° · 調整範囲 ±15°</small>
          </div>;
        })}
      </div>)}
    </div>
    <div className="calibration-save">
      <label className="calibration-check"><input type="checkbox" checked={aligned} disabled={!adjustable}
        onChange={event => setAligned(event.target.checked)} />12関節が下向きに揃ったことを確認しました</label>
      <Button disabled={!adjustable || !aligned} onClick={() => { setAligned(false); send({ type: 'calibrationSave' }); }}>
        <Save />この姿勢をゼロ点として保存・トルクOFF
      </Button>
    </div>
    <p>保存では静止した実測角を採取します。保存後は表示角と歩行制御の両方へ補正が適用され、再起動後も保持されます。</p>
    {calibration.savedAt && <p>最終保存：{new Date(calibration.savedAt).toLocaleString()}</p>}
    {(calibration.error || controlError) && <p className="control-error" role="alert">{calibration.error || controlError}</p>}
  </section>;
}
