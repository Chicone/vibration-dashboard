import { useState } from "react";
import axios from "axios";
import { Stage, Layer, Image as KonvaImage, Rect } from "react-konva";
import useImage from "use-image";
import "./App.css";

const API_BASE = "http://127.0.0.1:8002";

type UploadResponse = {
  job_id: string;
  filename: string;
  fps: number;
  frame_count: number;
  width: number;
  height: number;
  first_frame_url: string;
};

type Roi = {
  x: number;
  y: number;
  width: number;
  height: number;
};

function FrameViewer({
  imageUrl,
  originalWidth,
  originalHeight,
  roi,
  setRoi,
}: {
  imageUrl: string;
  originalWidth: number;
  originalHeight: number;
  roi: Roi | null;
  setRoi: (roi: Roi) => void;
}) {
  const [image] = useImage(imageUrl);
  const [drawing, setDrawing] = useState(false);
  const [start, setStart] = useState<{ x: number; y: number } | null>(null);

  const displayWidth = 900;
  const scale = displayWidth / originalWidth;
  const displayHeight = originalHeight * scale;

  function toOriginal(pos: { x: number; y: number }) {
    return {
      x: pos.x / scale,
      y: pos.y / scale,
    };
  }

  return (
    <Stage
      width={displayWidth}
      height={displayHeight}
      onMouseDown={(e) => {
        const pos = e.target.getStage()?.getPointerPosition();
        if (!pos) return;

        const p = toOriginal(pos);
        setStart(p);
        setDrawing(true);

        setRoi({
          x: p.x,
          y: p.y,
          width: 0,
          height: 0,
        });
      }}
      onMouseMove={(e) => {
        if (!drawing || !start) return;

        const pos = e.target.getStage()?.getPointerPosition();
        if (!pos) return;

        const p = toOriginal(pos);

        setRoi({
          x: Math.min(start.x, p.x),
          y: Math.min(start.y, p.y),
          width: Math.abs(p.x - start.x),
          height: Math.abs(p.y - start.y),
        });
      }}
      onMouseUp={() => {
        setDrawing(false);
        setStart(null);
      }}
    >
      <Layer>
        {image && (
          <KonvaImage
            image={image}
            width={displayWidth}
            height={displayHeight}
          />
        )}

        {roi && (
          <Rect
            x={roi.x * scale}
            y={roi.y * scale}
            width={roi.width * scale}
            height={roi.height * scale}
            stroke="lime"
            strokeWidth={2}
          />
        )}
      </Layer>
    </Stage>
  );
}

function App() {
  const [videoInfo, setVideoInfo] = useState<UploadResponse | null>(null);
  const [uploading, setUploading] = useState(false);
  const [roi, setRoi] = useState<Roi | null>(null);

  async function handleUpload(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);

    setUploading(true);
    setRoi(null);

    try {
      const response = await axios.post<UploadResponse>(
        `${API_BASE}/upload-video`,
        formData,
        {
          headers: {
            "Content-Type": "multipart/form-data",
          },
        }
      );

      setVideoInfo(response.data);
    } catch (error) {
      console.error(error);
      alert("Video upload failed");
    } finally {
      setUploading(false);
    }
  }

  return (
    <div className="app">
      <h1>Vibration Dashboard</h1>

      <div className="panel">
        <h2>Upload video</h2>
        <input type="file" accept="video/*" onChange={handleUpload} />
        {uploading && <p>Uploading...</p>}
      </div>

      {videoInfo && (
        <div className="workspace">
          <div className="metadata">
            <h2>Video metadata</h2>
            <p>Filename: {videoInfo.filename}</p>
            <p>FPS: {videoInfo.fps}</p>
            <p>Frames: {videoInfo.frame_count}</p>
            <p>
              Resolution: {videoInfo.width} × {videoInfo.height}
            </p>

            <h2>ROI</h2>
            {roi ? (
              <pre>{JSON.stringify(roi, null, 2)}</pre>
            ) : (
              <p>No ROI selected</p>
            )}
          </div>

          <div className="viewer">
            <h2>First frame</h2>
            <FrameViewer
              imageUrl={`${API_BASE}${videoInfo.first_frame_url}`}
              originalWidth={videoInfo.width}
              originalHeight={videoInfo.height}
              roi={roi}
              setRoi={setRoi}
            />
          </div>
        </div>
      )}
    </div>
  );
}

export default App;