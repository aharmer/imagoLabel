import { useEffect, useRef } from 'react';

/** A small picture of an image with an outline drawn on it. */
export function OutlineThumb({
  bitmap,
  polygon,
  imageWidth,
  imageHeight,
  tone,
  size = 200,
}: {
  bitmap: ImageBitmap | null;
  polygon: Array<[number, number]>;
  imageWidth: number;
  imageHeight: number;
  tone: 'ok' | 'review' | 'rejected';
  size?: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const k = size / Math.max(imageWidth, imageHeight);
    const w = Math.max(1, Math.round(imageWidth * k));
    const h = Math.max(1, Math.round(imageHeight * k));
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    const ctx = canvas.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (bitmap) ctx.drawImage(bitmap, 0, 0, w, h);
    if (polygon.length >= 3) {
      ctx.beginPath();
      polygon.forEach(([x, y], i) => (i ? ctx.lineTo(x * k, y * k) : ctx.moveTo(x * k, y * k)));
      ctx.closePath();
      const color = tone === 'ok' ? '#22c55e' : tone === 'review' ? '#f59e0b' : '#ef4444';
      ctx.fillStyle = `${color}33`;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = color;
      ctx.stroke();
    }
  }, [bitmap, polygon, imageWidth, imageHeight, tone, size]);
  return <canvas ref={ref} className="outline-thumb" />;
}
