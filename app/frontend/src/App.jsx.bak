import { useEffect, useRef, useState } from "react";

const API = "http://localhost:8000/api";

function formatTime(seconds) {
  const value = Math.max(0, Math.floor(seconds || 0));
  const minutes = Math.floor(value / 60);
  const remaining = value % 60;

  return `${String(minutes).padStart(2, "0")}:${String(remaining).padStart(2, "0")}`;
}

function getVideoId(objectName) {
  const filename = objectName.split("/").pop();
  return filename.replace(/\.[^.]+$/, "");
}

export default function App() {
  const [videos, setVideos] = useState([]);
  const [selectedId, setSelectedId] = useState("");
  const [query, setQuery] = useState("");
  const [uploading, setUploading] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  const videoRef = useRef(null);

  const selectedVideo = videos.find(
    (video) => video.id === selectedId
  );

  async function loadVideos() {
    try {
      const response = await fetch(`${API}/videos/`);
      if (!response.ok) throw new Error("Cannot load videos");

      const data = await response.json();

      const items = (data.videos || []).map((item) => ({
        ...item,
        id: getVideoId(item.object_name),
        filename: item.object_name.split("/").pop(),
      }));

      setVideos(items);

      setSelectedId((current) => {
        if (current && items.some((item) => item.id === current)) {
          return current;
        }
        return items[0]?.id || "";
      });
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => {
    loadVideos();
  }, []);

  async function handleUpload(event) {
    const file = event.target.files?.[0];
    if (!file) return;

    setError("");
    setMessage("");
    setResult(null);
    setUploading(true);

    try {
      const formData = new FormData();
      formData.append("video", file);

      const response = await fetch(`${API}/videos/upload`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Upload failed");
      }

      await loadVideos();
      setSelectedId(data.video_id);
      setMessage("Video uploaded successfully.");
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  }

  async function handleLocalize(event) {
    event.preventDefault();

    if (!selectedId) {
      setError("Please upload or select a video first.");
      return;
    }

    if (!query.trim()) {
      setError("Please enter a text query.");
      return;
    }

    setError("");
    setMessage("");
    setResult(null);
    setProcessing(true);

    try {
      const response = await fetch(
        `${API}/videos/${selectedId}/localize`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ query: query.trim() }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Localization failed");
      }

      setResult(data);
      setMessage("Localization completed.");
    } catch (err) {
      setError(err.message);
    } finally {
      setProcessing(false);
    }
  }

  function playSegment(segment) {
    if (!videoRef.current) return;

    videoRef.current.currentTime = segment.start;
    videoRef.current.play();
  }

  const scores = result?.similarities || [];
  const minScore = scores.length ? Math.min(...scores) : 0;
  const maxScore = scores.length ? Math.max(...scores) : 1;
  const scoreRange = maxScore - minScore || 1;

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/">
          <span className="brand-icon">T</span>
          <span>Text2Moment</span>
        </a>
        <span className="topbar-label">ZERO-SHOT VIDEO RETRIEVAL</span>
      </header>

      <section className="hero">
        <div className="eyebrow">VIDEO UNDERSTANDING WITH CLIP</div>
        <h1>
          Find the moment.
          <br />
          <span>Just describe it.</span>
        </h1>
        <p>
          Upload a video, enter a natural language query, and let CLIP
          identify the most relevant moments.
        </p>
      </section>

      <section className="workspace">
        <aside className="sidebar panel">
          <div className="section-heading">
            <div>
              <div className="section-kicker">YOUR LIBRARY</div>
              <h2>Videos</h2>
            </div>
            <span className="count">{videos.length}</span>
          </div>

          <label className={`upload-box ${uploading ? "disabled" : ""}`}>
            <span className="upload-symbol">＋</span>
            <strong>{uploading ? "Uploading..." : "Upload a video"}</strong>
            <small>MP4, MOV, AVI, MKV, WEBM</small>
            <input
              type="file"
              accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm"
              onChange={handleUpload}
              disabled={uploading}
            />
          </label>

          <div className="video-list">
            {videos.length === 0 && (
              <div className="empty-library">
                Your uploaded videos will appear here.
              </div>
            )}

            {videos.map((video) => (
              <button
                key={video.id}
                className={`video-item ${selectedId === video.id ? "active" : ""}`}
                onClick={() => {
                  setSelectedId(video.id);
                  setResult(null);
                  setError("");
                }}
              >
                <span className="video-file-icon">▶</span>
                <span className="video-item-text">
                  <strong>{video.filename}</strong>
                  <small>
                    {video.size
                      ? `${(video.size / (1024 * 1024)).toFixed(1)} MB`
                      : "Video"}
                  </small>
                </span>
                {selectedId === video.id && (
                  <span className="selected-dot" />
                )}
              </button>
            ))}
          </div>

          <button className="refresh-button" onClick={loadVideos}>
            ↻ Refresh library
          </button>
        </aside>

        <div className="main-column">
          <section className="panel video-panel">
            <div className="section-heading">
              <div>
                <div className="section-kicker">01 / VIDEO</div>
                <h2>Preview</h2>
              </div>
              {selectedVideo && (
                <span className="status-pill">VIDEO SELECTED</span>
              )}
            </div>

            {selectedVideo ? (
              <div className="video-container">
                <video
                  ref={videoRef}
                  key={selectedId}
                  src={`${API}/videos/${selectedId}/play`}
                  controls
                  playsInline
                />
              </div>
            ) : (
              <div className="video-placeholder">
                <span className="placeholder-icon">▷</span>
                <strong>No video selected</strong>
                <span>Upload a video or choose one from your library.</span>
              </div>
            )}

            {selectedVideo && (
              <div className="selected-filename">
                <span className="file-dot" />
                {selectedVideo.filename}
              </div>
            )}
          </section>

          <section className="panel query-panel">
            <div className="section-heading">
              <div>
                <div className="section-kicker">02 / TEXT QUERY</div>
                <h2>What are you looking for?</h2>
              </div>
            </div>

            <form onSubmit={handleLocalize}>
              <textarea
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="e.g. A person is riding a bicycle on the street..."
                rows={3}
              />

              <div className="query-footer">
                <span>Describe an action, scene, or event in natural language.</span>
                <button
                  className="primary-button"
                  type="submit"
                  disabled={processing || uploading || !selectedId}
                >
                  {processing ? (
                    <>
                      <span className="spinner" />
                      Analyzing...
                    </>
                  ) : (
                    <>Find moments <span>→</span></>
                  )}
                </button>
              </div>
            </form>
          </section>

          {error && <div className="alert error-alert">{error}</div>}
          {message && !error && (
            <div className="alert success-alert">{message}</div>
          )}

          {result && (
            <section className="panel results-panel">
              <div className="section-heading">
                <div>
                  <div className="section-kicker">03 / LOCALIZATION</div>
                  <h2>Relevant moments</h2>
                </div>
                <span className="count">{result.segments.length} segments</span>
              </div>

              <div className="query-summary">
                <span className="query-mark">“</span>
                <span>{result.query}</span>
              </div>

              <div className="stats-row">
                <div className="stat">
                  <small>VIDEO DURATION</small>
                  <strong>{formatTime(result.duration)}</strong>
                </div>
                <div className="stat">
                  <small>SAMPLED FRAMES</small>
                  <strong>{result.num_frames}</strong>
                </div>
                <div className="stat">
                  <small>DEVICE</small>
                  <strong>{result.device}</strong>
                </div>
                <div className="stat">
                  <small>SAMPLING</small>
                  <strong>{result.sample_interval}s</strong>
                </div>
              </div>

              <div className="result-list">
                {result.segments.map((segment, index) => (
                  <button
                    className="result-item"
                    key={`${segment.start}-${segment.end}`}
                    onClick={() => playSegment(segment)}
                  >
                    <span className="result-rank">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    <span className="result-time">
                      <strong>
                        {formatTime(segment.start)} – {formatTime(segment.end)}
                      </strong>
                      <small>
                        Duration: {(segment.end - segment.start).toFixed(1)}s
                      </small>
                    </span>
                    <span className="result-score">
                      <strong>{segment.score.toFixed(4)}</strong>
                      <small>SIMILARITY</small>
                    </span>
                    <span className="result-play">▶</span>
                  </button>
                ))}
              </div>

              {result.segments.length === 0 && (
                <div className="empty-results">
                  No relevant segment was returned.
                </div>
              )}

              <div className="similarity-section">
                <div className="similarity-heading">
                  <strong>Frame similarity timeline</strong>
                  <small>One bar represents a 2-second interval</small>
                </div>
                <div className="similarity-bars">
                  {scores.map((score, index) => {
                    const normalized = (score - minScore) / scoreRange;
                    return (
                      <div
                        key={index}
                        className="similarity-bar"
                        style={{ height: `${Math.max(8, 12 + normalized * 48)}px` }}
                        title={`${formatTime(index * 2)} · ${score.toFixed(4)}`}
                      />
                    );
                  })}
                </div>
                <div className="timeline-labels">
                  <span>00:00</span>
                  <span>{formatTime(result.duration)}</span>
                </div>
              </div>

              <p className="score-note">
                Similarity scores are cosine similarities between normalized
                CLIP image and text embeddings. They are not probabilities.
              </p>
            </section>
          )}
        </div>
      </section>

      <footer className="footer">
        <span>Text2Moment</span>
        <span>OpenAI CLIP ViT-B/32 · Zero-shot localization</span>
      </footer>
    </main>
  );
}
