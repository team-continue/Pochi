"use client";

import { useCallback, useEffect, useRef, useState, type PointerEvent } from 'react';
import { Button } from '@/components/ui/button';
import type { LauncherState } from '@/components/launcher-panel';

type Point = [number, number];
function Stick({ label, caption, disabled, onChange }: {
  label: string; caption: string; disabled: boolean; onChange: (point: Point) => void;
}) {
  const [point, setPoint] = useState<Point>([0, 0]);
  const pointer = useRef<number | null>(null);
  const reset = useCallback(() => {
    pointer.current = null;
    setPoint([0, 0]);
    onChange([0, 0]);
  }, [onChange]);
  useEffect(() => { if (disabled) reset(); }, [disabled, reset]);
  const move = (event: PointerEvent<HTMLDivElement>) => {
    if (disabled || pointer.current !== event.pointerId) return;
    const box = event.currentTarget.getBoundingClientRect();
    const radius = Math.min(box.width, box.height) * 0.36;
    let x = (event.clientX - box.left - box.width / 2) / radius;
    let y = (event.clientY - box.top - box.height / 2) / radius;
    const length = Math.hypot(x, y);
    if (length > 1) { x /= length; y /= length; }
    const next: Point = [x, y];
    setPoint(next);
    onChange(next);
  };
  return <div className="joystick-stick-wrap">
    <strong>{label}</strong>
    <div role="group" aria-label={label} aria-disabled={disabled} tabIndex={disabled ? -1 : 0}
      className={`joystick-stick ${disabled ? 'is-disabled' : ''}`}
      onPointerDown={event => {
        if (disabled || pointer.current !== null) return;
        event.preventDefault(); pointer.current = event.pointerId;
        event.currentTarget.setPointerCapture(event.pointerId); move(event);
      }}
      onPointerMove={move}
      onPointerUp={event => { if (pointer.current === event.pointerId) reset(); }}
      onPointerCancel={event => { if (pointer.current === event.pointerId) reset(); }}
      onLostPointerCapture={event => { if (pointer.current === event.pointerId) reset(); }}
      onBlur={reset}
      onKeyDown={event => {
        const direction: Record<string, Point> = { ArrowUp: [0, -0.5], ArrowDown: [0, 0.5],
          ArrowLeft: [-0.5, 0], ArrowRight: [0.5, 0] };
        if (disabled || !direction[event.key]) return;
        event.preventDefault(); setPoint(direction[event.key]); onChange(direction[event.key]);
      }}
      onKeyUp={event => { if (event.key.startsWith('Arrow')) { event.preventDefault(); reset(); } }}>
      <span className="joystick-cross horizontal" /><span className="joystick-cross vertical" />
      <span className="joystick-knob" style={{ left: `${50 + point[0] * 36}%`, top: `${50 + point[1] * 36}%` }} />
    </div>
    <small>{caption}</small>
  </div>;
}

export function JoystickPanel({ launcher, connected, send, onClose, controlError }: {
  launcher: LauncherState; connected: boolean; send: (message: object) => void;
  onClose: () => void; controlError: string;
}) {
  const [enabled, setEnabled] = useState(false);
  const [speed, setSpeed] = useState(0.2);
  const [axes, setAxes] = useState<[number, number, number]>([0, 0, 0]);
  const [error, setError] = useState('');
  const current = useRef({ enabled: false, speed: 0.2, axes: [0, 0, 0], paused: false });
  const available = connected && launcher.running && !launcher.stopping;
  const stop = useCallback(() => {
    current.current.enabled = false; current.current.axes = [0, 0, 0];
    setEnabled(false); setAxes([0, 0, 0]);
  }, []);
  const frame = useCallback(() => send({ type: 'launcherJoystick',
    enabled: current.current.enabled, axes: current.current.axes, speed: current.current.speed }), [send]);
  useEffect(() => {
    stop(); current.current.paused = false;
    if (!available) return;
    frame(); // Always establish ownership with LB OFF.
    const timer = setInterval(() => {
      if (!current.current.paused && document.visibilityState === 'visible') frame();
    }, 50);
    return () => { clearInterval(timer); send({ type: 'launcherJoystickRelease' }); };
  }, [available, launcher.pid, send, frame, stop]);
  useEffect(() => {
    const suspend = () => {
      stop(); current.current.paused = true; send({ type: 'launcherJoystickRelease' });
    };
    const visibility = () => { if (document.visibilityState !== 'visible') suspend(); };
    window.addEventListener('blur', suspend);
    window.addEventListener('pagehide', suspend);
    document.addEventListener('visibilitychange', visibility);
    return () => {
      window.removeEventListener('blur', suspend); window.removeEventListener('pagehide', suspend);
      document.removeEventListener('visibilitychange', visibility);
    };
  }, [send, stop]);
  useEffect(() => {
    if (controlError) {
      stop(); current.current.paused = true; setError(controlError);
      send({ type: 'launcherJoystickRelease' });
    }
  }, [controlError, stop, send]);
  const changeAxis = useCallback((index: number, value: number) => {
    current.current.axes[index] = current.current.enabled && Math.abs(value) > 0.05 ? value : 0;
    setAxes([...current.current.axes] as [number, number, number]);
  }, []);
  const left = useCallback(([x, y]: Point) => { changeAxis(0, -y); changeAxis(1, -x); }, [changeAxis]);
  const right = useCallback(([x]: Point) => changeAxis(2, -x), [changeAxis]);
  const action = (key: string) => {
    stop(); current.current.paused = false; frame();
    send({ type: 'launcherKey', key });
  };
  return <section className="calibration-panel joystick-panel" aria-label="操縦桿">
    <div className="calibration-heading">
      <div><span className="eyebrow">VIRTUAL CONTROLLER</span><h2>操縦桿</h2></div>
      <Button variant="outline" onClick={() => { stop(); send({ type: 'launcherJoystickRelease' }); onClose(); }}>閉じる</Button>
    </div>
    <p>LBを押すたびに操縦 ON / OFF。左スティックで前後・横移動、右で旋回します。指を離すと中央に戻ります。画面を離れた後はLBを入れ直してください。</p>
    {!launcher.running && <p role="status">上の「起動」から歩行プログラムを起動してください。</p>}
    <div className="joystick-toolbar">
      <Button size="lg" variant={enabled ? 'default' : 'outline'} disabled={!available}
        aria-pressed={enabled} onClick={() => {
          const wasPaused = current.current.paused;
          stop(); current.current.paused = false; setError('');
          if (wasPaused) frame();
          current.current.enabled = !enabled;
          setEnabled(!enabled); frame();
        }}>LB · 操縦 {enabled ? 'ON' : 'OFF'}</Button>
      <Button variant="destructive" disabled={!available} onClick={() => action(' ')}>速度ゼロ</Button>
      <label className="joystick-speed">速度上限 <strong>{Math.round(speed * 100)}%</strong>
        <input type="range" min="10" max="100" step="10" value={speed * 100}
          aria-label="速度上限" disabled={!available || enabled} onChange={event => {
            const value = Number(event.target.value) / 100; setSpeed(value); current.current.speed = value;
          }} /></label>
      <span role="status">{!connected ? '未接続' : launcher.stopping ? '停止中' : enabled ? '操縦有効' : '操縦無効'}</span>
    </div>
    <div className="joystick-sticks">
      <Stick label="移動" caption="↑ 前進 · ↓ 後退 · ← 左 · → 右" disabled={!available || !enabled} onChange={left} />
      <div className="joystick-readout"><span>指令 / 学習範囲</span>
        <strong>前後 {Math.round(axes[0] * speed * 100)}%</strong>
        <strong>左右 {Math.round(axes[1] * speed * 100)}%</strong>
        <strong>旋回 {Math.round(axes[2] * speed * 100)}%</strong>
      </div>
      <Stick label="旋回" caption="← 左旋回 · → 右旋回" disabled={!available || !enabled} onChange={right} />
    </div>
    <div className="launcher-keys">
      {[['d', 'START · ダンピング切替'], ['1', 'A · 立つ'], ['2', 'B · しゃがむ'],
        ['3', 'X · 伏せる'], ['4', 'Y · 自動屈伸'], ['r', 'RB · 歩行に戻る']].map(([key, label]) =>
        <Button key={key} variant="outline" disabled={!available} onClick={() => action(key)}>{label}</Button>)}
      <Button variant="destructive" disabled={!available} onClick={() => {
        stop(); send({ type: 'launcherStop' });
      }}>終了 · トルクOFF</Button>
    </div>
    {error && <p role="alert" className="control-error">{error}</p>}
  </section>;
}
