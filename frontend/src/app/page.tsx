'use client';
import { useState, useRef, useEffect, useCallback } from 'react';

type Status = 'idle' | 'listening' | 'processing' | 'speaking';
type Message = { role: 'user' | 'persona'; text: string; timestamp: Date };

const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000';
const WS_URL = `${BACKEND_URL.replace(/^http/, 'ws')}/ws`;
const API_URL = `${BACKEND_URL}/api`;
// Яка постать на сторінці: frontend/.env.local → NEXT_PUBLIC_PERSONA_ID=shevchenko
const PERSONA_ID = process.env.NEXT_PUBLIC_PERSONA_ID || 'stetsko';

type Persona = {
  id: string;
  name: string;
  short_name: string | null;
  short_name_genitive: string | null;
  years: string;
  role: string | null;
  quote: string | null;
  quote_author: string | null;
  photo_url: string | null;
};

function base64ToBlob(base64: string, mime: string): Blob {
  const bytes = atob(base64);
  const arr = new Uint8Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) arr[i] = bytes.charCodeAt(i);
  return new Blob([arr], { type: mime });
}

export default function ZhyvaIstoriya() {
  const [status, setStatus] = useState<Status>('idle');
  const [statusMsg, setStatusMsg] = useState('Натисни мікрофон і говори');
  const [messages, setMessages] = useState<Message[]>([]);
  const [photoUrl, setPhotoUrl] = useState<string | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [isConnected, setIsConnected] = useState(false);
  const [persona, setPersona] = useState<Persona | null>(null);
  const [personaName, setPersonaName] = useState('');
  const [transcript, setTranscript] = useState('');
  const [isTalking, setIsTalking] = useState(false);
  const [particles, setParticles] = useState<{id:number,x:number,y:number,size:number,speed:number,opacity:number}[]>([]);

  const wsRef = useRef<WebSocket | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const videoRef = useRef<HTMLVideoElement>(null);
  const chatRef = useRef<HTMLDivElement>(null);

  // Опис постаті (ім'я, роки, фото, цитата) — з бекенду, personas/<id>.json
  useEffect(() => {
    fetch(`${API_URL}/personas/${PERSONA_ID}`)
      .then(r => (r.ok ? r.json() : Promise.reject(r.status)))
      .then((p: Persona) => {
        setPersona(p);
        document.title = `Жива Історія — ${p.name}`;
        setPersonaName(prev => prev || p.name);
        if (p.photo_url) setPhotoUrl(`${BACKEND_URL}${p.photo_url}`);
      })
      .catch(() => setStatusMsg(`❌ Постать «${PERSONA_ID}» не знайдена на бекенді`));
  }, []);

  const shortName = persona?.short_name || personaName.split(' ').slice(-1)[0] || '';

  // Particles effect
  useEffect(() => {
    const pts = Array.from({length: 30}, (_, i) => ({
      id: i,
      x: Math.random() * 100,
      y: Math.random() * 100,
      size: Math.random() * 3 + 1,
      speed: Math.random() * 0.3 + 0.1,
      opacity: Math.random() * 0.4 + 0.1,
    }));
    setParticles(pts);
  }, []);

  useEffect(() => {
    chatRef.current?.scrollTo({ top: chatRef.current.scrollHeight, behavior: 'smooth' });
  }, [messages]);

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;
    const ws = new WebSocket(`${WS_URL}/${PERSONA_ID}`);
    wsRef.current = ws;

    ws.onopen = () => { setIsConnected(true); setStatusMsg("З'єднано. Говори зі мною!"); };

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      switch (data.type) {
        case 'greeting':
          setPersonaName(data.persona);
          setMessages(prev => [...prev, { role: 'persona', text: data.text, timestamp: new Date() }]);
          setStatus('idle');
          setStatusMsg('Натисни мікрофон і говори');
          break;
        case 'status':
          setStatusMsg(data.message);
          break;
        case 'transcription':
          setTranscript(data.text);
          setMessages(prev => [...prev, { role: 'user', text: data.text, timestamp: new Date() }]);
          break;
        case 'response_text':
          setMessages(prev => [...prev, { role: 'persona', text: data.text, timestamp: new Date() }]);
          break;
        case 'video':
          if (data.url || data.video) {
            const url = data.url || data.video;
            setVideoUrl(url);
            setStatus('speaking');
            setIsTalking(true);
            setStatusMsg('');
            setTimeout(() => {
              if (videoRef.current) {
                videoRef.current.src = url;
                videoRef.current.load();
                videoRef.current.play().catch(() => setStatusMsg('Натисніть на відео щоб увімкнути звук'));
                videoRef.current.onended = () => { setStatus('idle'); setIsTalking(false); setStatusMsg('Натисни мікрофон і говори'); setVideoUrl(null); };
              }
            }, 50);
          }
          break;
        case 'audio':
          if (data.url || data.audio) {
            const url = data.url || (data.audio ? URL.createObjectURL(base64ToBlob(data.audio, 'audio/wav')) : null);
            if (url) {
              const audio = new Audio(url);
              setStatus('speaking');
              setIsTalking(true);
              setStatusMsg('🔊 Слухай...');
              audio.play().catch(console.error);
              audio.onended = () => { setStatus('idle'); setIsTalking(false); setStatusMsg('Натисни мікрофон і говори'); };
            }
          }
          break;
        case 'response_text_only':
          setStatus('idle');
          setStatusMsg('Відповідь отримано (TTS недоступний)');
          break;
        case 'error':
          setStatus('idle');
          setStatusMsg(`❌ ${data.message}`);
          break;
      }
    };

    ws.onclose = () => { setIsConnected(false); setStatusMsg("З'єднання втрачено. Перезавантаж сторінку."); };
    ws.onerror = () => { setStatusMsg('❌ Не вдалось підключитись до backend'); };
  }, []);

  useEffect(() => {
    const t = setTimeout(() => connect(), 100);
    return () => clearTimeout(t);
  }, [connect]);

  const startRecording = async () => {
    if (status !== 'idle') return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
      mediaRecorderRef.current = recorder;
      audioChunksRef.current = [];
      recorder.ondataavailable = (e) => { if (e.data.size > 0) audioChunksRef.current.push(e.data); };
      recorder.onstop = async () => {
        stream.getTracks().forEach(t => t.stop());
        const blob = new Blob(audioChunksRef.current, { type: 'audio/webm' });
        const reader = new FileReader();
        reader.onload = () => {
          const base64 = (reader.result as string).split(',')[1];
          wsRef.current?.send(JSON.stringify({ type: 'audio', audio: base64 }));
          setStatus('processing');
          setStatusMsg('🎙️ Розпізнаю...');
          setTranscript('');
        };
        reader.readAsDataURL(blob);
      };
      recorder.start();
      setStatus('listening');
      setStatusMsg('🔴 Слухаю... Відпусти коли скінчиш');
    } catch { setStatusMsg('❌ Немає доступу до мікрофона'); }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current?.state === 'recording') mediaRecorderRef.current.stop();
  };

  const isRecording = status === 'listening';
  const isProcessing = status === 'processing';
  const isSpeaking = status === 'speaking';

  const getMicIcon = () => {
    if (isRecording) return '⏹';
    if (isProcessing) return '⌛';
    if (isSpeaking) return '🔊';
    return '🎤';
  };

  const getMicLabel = () => {
    if (isRecording) return 'Відпусти щоб надіслати';
    if (isProcessing) return 'Обробляю вашу мову...';
    if (isSpeaking) return shortName ? `${shortName} говорить...` : 'Говорить...';
    return 'Утримуй та говори';
  };

  return (
    <div className="root">
      {/* Animated background particles */}
      <div className="particles">
        {particles.map(p => (
          <div key={p.id} className="particle" style={{
            left: `${p.x}%`,
            top: `${p.y}%`,
            width: p.size,
            height: p.size,
            opacity: p.opacity,
            animationDuration: `${8 / p.speed}s`,
          }} />
        ))}
      </div>

      {/* Ambient glow orbs */}
      <div className="orb orb1" />
      <div className="orb orb2" />
      <div className="orb orb3" />

      <div className="container">

        {/* ── HEADER ── */}
        <header className="header">
          <div className="header-left">
            <div className="header-icon">
              <span>🏛️</span>
            </div>
            <div>
              <h1 className="title">Жива Історія</h1>
              <p className="subtitle">Говори з тими, хто змінив Україну</p>
            </div>
          </div>
          <div className={`connection-badge ${isConnected ? 'connected' : 'disconnected'}`}>
            <span className="connection-dot" />
            {isConnected ? 'Підключено' : 'Відключено'}
          </div>
        </header>

        {/* ── MAIN LAYOUT ── */}
        <div className="main-grid">

          {/* ── LEFT PANEL ── */}
          <div className="left-panel">

            {/* Portrait card */}
            <div className="portrait-card">
              <div className="portrait-glow" />
              <div className={`portrait-wrapper ${isRecording ? 'recording' : ''} ${isTalking ? 'talking' : ''}`}>
                {videoUrl ? (
                  <video ref={videoRef} className="portrait-media" playsInline autoPlay />
                ) : photoUrl ? (
                  <img src={photoUrl} alt={personaName} className="portrait-media" />
                ) : (
                  <div className="portrait-placeholder">
                    <div className="placeholder-icon">👤</div>
                  </div>
                )}

                {/* Recording ring */}
                {isRecording && (
                  <>
                    <div className="ring ring1" />
                    <div className="ring ring2" />
                  </>
                )}

                {/* Talking wave */}
                {isTalking && (
                  <div className="talking-indicator">
                    <span /><span /><span /><span /><span />
                  </div>
                )}
              </div>

              {/* Persona info */}
              <div className="persona-info">
                <h2 className="persona-name">{personaName}</h2>
                <div className="persona-divider" />
                {persona?.years && <p className="persona-years">{persona.years.replace('–', ' – ')}</p>}
                {persona?.role && <p className="persona-role">{persona.role}</p>}
                <p className="ai-notice">
                  🤖 AI-реконструкція. Голос і відповіді генерує штучний інтелект —
                  це не справжні слова чи цитати{persona?.short_name_genitive ? ` ${persona.short_name_genitive}` : ''}.
                </p>
              </div>
            </div>

            {/* Quote */}
            {persona?.quote && (
              <div className="quote-card">
                <p className="quote-text">"{persona.quote}"</p>
                {persona.quote_author && <p className="quote-author">— {persona.quote_author}</p>}
              </div>
            )}

          </div>

          {/* ── RIGHT PANEL ── */}
          <div className="right-panel">

            {/* Status bar */}
            <div className="status-bar">
              <div className={`status-indicator ${status}`} />
              <span className="status-text">{statusMsg}</span>
              {isProcessing && <div className="status-spinner" />}
            </div>

            {/* Transcript */}
            {transcript && (
              <div className="transcript-box">
                <span className="transcript-label">Ти сказав</span>
                <span className="transcript-text">"{transcript}"</span>
              </div>
            )}

            {/* Chat */}
            <div ref={chatRef} className="chat">
              {messages.length === 0 && (
                <div className="empty-chat">
                  <div className="empty-icon">💬</div>
                  <p className="empty-title">Почни розмову</p>
                  <p className="empty-sub">Натисни мікрофон і говори українською 🇺🇦</p>
                </div>
              )}

              {messages.map((msg, i) => (
                <div key={i} className={`message-row ${msg.role}`}>
                  <div className={`message-bubble ${msg.role}`}>
                    <span className="message-author">
                      {msg.role === 'user' ? '👤 Ти' : `🏛️ ${personaName.split(' ')[0]}`}
                    </span>
                    <p className="message-text">{msg.text}</p>
                    <span className="message-time">
                      {msg.timestamp.toLocaleTimeString('uk-UA', { hour: '2-digit', minute: '2-digit' })}
                    </span>
                  </div>
                </div>
              ))}

              {isProcessing && (
                <div className="message-row persona">
                  <div className="message-bubble persona typing-bubble">
                    <span className="message-author">🏛️ {personaName.split(' ')[0]}</span>
                    <div className="typing-dots">
                      <span /><span /><span />
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Mic area */}
            <div className="mic-area">
              {/* Audio wave visualization */}
              <div className={`wave-container ${isRecording ? 'active' : ''}`}>
                {Array.from({length: 7}).map((_, i) => (
                  <div key={i} className="wave-bar" style={{ animationDelay: `${i * 0.1}s` }} />
                ))}
              </div>

              <button
                className={`mic-button ${status}`}
                onMouseDown={startRecording}
                onMouseUp={stopRecording}
                onTouchStart={startRecording}
                onTouchEnd={stopRecording}
                disabled={isProcessing || isSpeaking || !isConnected}
              >
                <span className="mic-icon">{getMicIcon()}</span>
                {isRecording && <div className="mic-pulse" />}
              </button>

              <p className="mic-label">{getMicLabel()}</p>

              {/* Keyboard hint */}
              <p className="mic-hint">Утримуй пробіл для запису</p>
            </div>
          </div>
        </div>

        {/* ── FOOTER ── */}
        <footer className="footer">
          <div className="footer-tech">
            <span className="tech-badge">Whisper STT</span>
            <span className="tech-sep">·</span>
            <span className="tech-badge">Ollama LLM</span>
            <span className="tech-sep">·</span>
            <span className="tech-badge">Ukrainian TTS</span>
          </div>
          <p className="footer-copy">Проект "Жива Історія" · Збережи українську спадщину</p>
          <p className="footer-copy">Голос, образ і відповіді згенеровані штучним інтелектом і можуть містити неточності.</p>
        </footer>
      </div>

      <style suppressHydrationWarning>{`
        @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,700;1,400&family=Inter:wght@300;400;500;600&family=Crimson+Pro:ital,wght@0,400;0,600;1,400&display=swap');

        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

        .root {
          min-height: 100vh;
          background: #080510;
          font-family: 'Inter', sans-serif;
          position: relative;
          overflow: hidden;
        }

        /* ── Ambient orbs ── */
        .orb {
          position: fixed;
          border-radius: 50%;
          filter: blur(80px);
          pointer-events: none;
          z-index: 0;
        }
        .orb1 {
          width: 600px; height: 600px;
          background: radial-gradient(circle, rgba(120,60,20,0.25), transparent 70%);
          top: -200px; left: -100px;
          animation: orbFloat 12s ease-in-out infinite;
        }
        .orb2 {
          width: 500px; height: 500px;
          background: radial-gradient(circle, rgba(80,40,10,0.2), transparent 70%);
          bottom: -150px; right: -100px;
          animation: orbFloat 15s ease-in-out infinite reverse;
        }
        .orb3 {
          width: 400px; height: 400px;
          background: radial-gradient(circle, rgba(201,169,110,0.08), transparent 70%);
          top: 50%; left: 50%;
          transform: translate(-50%, -50%);
          animation: orbPulse 8s ease-in-out infinite;
        }
        @keyframes orbFloat {
          0%, 100% { transform: translate(0, 0); }
          50% { transform: translate(30px, 30px); }
        }
        @keyframes orbPulse {
          0%, 100% { opacity: 0.5; transform: translate(-50%,-50%) scale(1); }
          50% { opacity: 1; transform: translate(-50%,-50%) scale(1.2); }
        }

        /* ── Particles ── */
        .particles { position: fixed; inset: 0; pointer-events: none; z-index: 0; }
        .particle {
          position: absolute;
          border-radius: 50%;
          background: rgba(201,169,110,0.6);
          animation: particleFloat linear infinite;
        }
        @keyframes particleFloat {
          0% { transform: translateY(0) rotate(0deg); opacity: 0; }
          10% { opacity: 1; }
          90% { opacity: 1; }
          100% { transform: translateY(-100vh) rotate(360deg); opacity: 0; }
        }

        /* ── Container ── */
        .container {
          position: relative;
          z-index: 1;
          max-width: 1200px;
          margin: 0 auto;
          padding: 24px 24px;
          min-height: 100vh;
          display: flex;
          flex-direction: column;
          gap: 24px;
        }

        /* ── Header ── */
        .header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 20px 28px;
          background: rgba(255,255,255,0.02);
          border: 1px solid rgba(201,169,110,0.15);
          border-radius: 20px;
          backdrop-filter: blur(20px);
        }
        .header-left { display: flex; align-items: center; gap: 16px; }
        .header-icon {
          width: 52px; height: 52px;
          background: linear-gradient(135deg, rgba(201,169,110,0.2), rgba(201,169,110,0.05));
          border: 1px solid rgba(201,169,110,0.3);
          border-radius: 14px;
          display: flex; align-items: center; justify-content: center;
          font-size: 26px;
        }
        .title {
          font-family: 'Playfair Display', serif;
          font-size: 26px;
          font-weight: 700;
          background: linear-gradient(135deg, #e8c97a, #c9a96e, #a07840);
          -webkit-background-clip: text;
          -webkit-text-fill-color: transparent;
          background-clip: text;
          letter-spacing: 0.02em;
        }
        .subtitle {
          font-size: 13px;
          color: rgba(201,169,110,0.5);
          margin-top: 3px;
          font-family: 'Crimson Pro', serif;
          font-style: italic;
        }
        .connection-badge {
          display: flex; align-items: center; gap: 8px;
          padding: 8px 16px;
          border-radius: 30px;
          font-size: 13px;
          font-weight: 500;
          transition: all 0.3s;
        }
        .connection-badge.connected {
          background: rgba(34,197,94,0.1);
          border: 1px solid rgba(34,197,94,0.3);
          color: #86efac;
        }
        .connection-badge.disconnected {
          background: rgba(239,68,68,0.1);
          border: 1px solid rgba(239,68,68,0.3);
          color: #fca5a5;
        }
        .connection-dot {
          width: 8px; height: 8px;
          border-radius: 50%;
          animation: pulse 2s ease infinite;
        }
        .connected .connection-dot { background: #22c55e; box-shadow: 0 0 8px #22c55e; }
        .disconnected .connection-dot { background: #ef4444; }
        @keyframes pulse {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.5; }
        }

        /* ── Main Grid ── */
        .main-grid {
          display: grid;
          grid-template-columns: 320px 1fr;
          gap: 20px;
          flex: 1;
        }

        /* ── Left Panel ── */
        .left-panel {
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        /* Portrait card */
        .portrait-card {
          background: rgba(255,255,255,0.02);
          border: 1px solid rgba(201,169,110,0.15);
          border-radius: 24px;
          padding: 24px;
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 20px;
          position: relative;
          overflow: hidden;
          backdrop-filter: blur(20px);
        }
        .portrait-glow {
          position: absolute;
          top: -50px; left: 50%;
          transform: translateX(-50%);
          width: 200px; height: 200px;
          background: radial-gradient(circle, rgba(201,169,110,0.12), transparent 70%);
          pointer-events: none;
        }
        .portrait-wrapper {
          position: relative;
          width: 200px;
          height: 260px;
          border-radius: 16px;
          overflow: hidden;
          transition: all 0.3s;
        }
        .portrait-wrapper.recording {
          box-shadow: 0 0 0 3px #ef4444, 0 0 40px rgba(239,68,68,0.4);
        }
        .portrait-wrapper.talking {
          box-shadow: 0 0 0 3px #c9a96e, 0 0 40px rgba(201,169,110,0.3);
        }
        .portrait-media {
          width: 100%; height: 100%;
          object-fit: cover;
          border-radius: 16px;
        }
        .portrait-placeholder {
          width: 100%; height: 100%;
          background: rgba(201,169,110,0.05);
          border: 2px dashed rgba(201,169,110,0.2);
          border-radius: 16px;
          display: flex; flex-direction: column;
          align-items: center; justify-content: center;
          gap: 12px;
          cursor: pointer;
          transition: all 0.3s;
        }
        .portrait-placeholder:hover { background: rgba(201,169,110,0.08); border-color: rgba(201,169,110,0.4); }
        .placeholder-icon { font-size: 56px; opacity: 0.4; }

        /* Recording rings */
        .ring {
          position: absolute;
          inset: -4px;
          border-radius: 20px;
          border: 2px solid rgba(239,68,68,0.6);
          animation: ringExpand 1.5s ease-out infinite;
          pointer-events: none;
        }
        .ring2 { animation-delay: 0.5s; }
        @keyframes ringExpand {
          0% { transform: scale(1); opacity: 0.8; }
          100% { transform: scale(1.1); opacity: 0; }
        }

        /* Talking indicator */
        .talking-indicator {
          position: absolute;
          bottom: 12px;
          left: 50%;
          transform: translateX(-50%);
          display: flex;
          gap: 3px;
          align-items: flex-end;
          height: 20px;
        }
        .talking-indicator span {
          width: 4px;
          background: #c9a96e;
          border-radius: 2px;
          animation: talkWave 0.8s ease-in-out infinite alternate;
        }
        .talking-indicator span:nth-child(1) { height: 6px; animation-delay: 0s; }
        .talking-indicator span:nth-child(2) { height: 14px; animation-delay: 0.1s; }
        .talking-indicator span:nth-child(3) { height: 20px; animation-delay: 0.2s; }
        .talking-indicator span:nth-child(4) { height: 14px; animation-delay: 0.3s; }
        .talking-indicator span:nth-child(5) { height: 6px; animation-delay: 0.4s; }
        @keyframes talkWave {
          from { transform: scaleY(0.4); opacity: 0.6; }
          to { transform: scaleY(1); opacity: 1; }
        }

        /* Persona info */
        .persona-info { text-align: center; width: 100%; }
        .persona-name {
          font-family: 'Playfair Display', serif;
          font-size: 19px;
          font-weight: 700;
          color: #e2c97a;
          margin-bottom: 10px;
        }
        .persona-divider {
          width: 60px; height: 1px;
          background: linear-gradient(to right, transparent, rgba(201,169,110,0.5), transparent);
          margin: 0 auto 10px;
        }
        .persona-years { color: rgba(201,169,110,0.5); font-size: 13px; margin-bottom: 4px; }
        .persona-role { color: rgba(201,169,110,0.35); font-size: 11px; letter-spacing: 0.1em; text-transform: uppercase; }

        /* Quote card */
        .quote-card {
          padding: 16px 20px;
          background: rgba(201,169,110,0.04);
          border-left: 3px solid rgba(201,169,110,0.4);
          border-radius: 0 12px 12px 0;
        }
        .quote-text {
          font-family: 'Crimson Pro', serif;
          font-style: italic;
          font-size: 15px;
          color: rgba(201,169,110,0.7);
          line-height: 1.6;
          margin-bottom: 6px;
        }
        .quote-author { font-size: 11px; color: rgba(201,169,110,0.35); letter-spacing: 0.05em; }

        /* ── Right Panel ── */
        .right-panel {
          display: flex;
          flex-direction: column;
          background: rgba(255,255,255,0.02);
          border: 1px solid rgba(201,169,110,0.12);
          border-radius: 24px;
          overflow: hidden;
          backdrop-filter: blur(20px);
        }

        /* Status bar */
        .status-bar {
          display: flex; align-items: center; gap: 10px;
          padding: 14px 20px;
          background: rgba(0,0,0,0.3);
          border-bottom: 1px solid rgba(201,169,110,0.08);
          min-height: 48px;
        }
        .status-indicator {
          width: 10px; height: 10px;
          border-radius: 50%;
          flex-shrink: 0;
          transition: all 0.3s;
        }
        .status-indicator.idle { background: #475569; }
        .status-indicator.listening { background: #ef4444; box-shadow: 0 0 10px rgba(239,68,68,0.6); animation: pulse 1s infinite; }
        .status-indicator.processing { background: #f59e0b; box-shadow: 0 0 10px rgba(245,158,11,0.6); animation: pulse 0.5s infinite; }
        .status-indicator.speaking { background: #22c55e; box-shadow: 0 0 10px rgba(34,197,94,0.6); animation: pulse 1.5s infinite; }
        .status-text { color: rgba(201,169,110,0.7); font-size: 13px; flex: 1; }
        .status-spinner {
          width: 16px; height: 16px;
          border: 2px solid rgba(201,169,110,0.2);
          border-top-color: #c9a96e;
          border-radius: 50%;
          animation: spin 0.8s linear infinite;
          flex-shrink: 0;
        }
        @keyframes spin { to { transform: rotate(360deg); } }

        /* Transcript */
        .transcript-box {
          margin: 12px 16px 0;
          padding: 10px 14px;
          background: rgba(201,169,110,0.05);
          border: 1px solid rgba(201,169,110,0.12);
          border-radius: 10px;
          display: flex; gap: 8px; align-items: baseline;
        }
        .transcript-label {
          font-size: 11px;
          font-weight: 600;
          color: rgba(201,169,110,0.4);
          text-transform: uppercase;
          letter-spacing: 0.06em;
          white-space: nowrap;
        }
        .transcript-text { font-size: 13px; color: #d4b878; font-style: italic; }

        /* Chat */
        .chat {
          flex: 1;
          overflow-y: auto;
          padding: 16px;
          display: flex;
          flex-direction: column;
          gap: 14px;
          min-height: 280px;
          max-height: 400px;
          scrollbar-width: thin;
          scrollbar-color: rgba(201,169,110,0.2) transparent;
        }
        .chat::-webkit-scrollbar { width: 4px; }
        .chat::-webkit-scrollbar-thumb { background: rgba(201,169,110,0.2); border-radius: 2px; }

        .empty-chat {
          flex: 1;
          display: flex; flex-direction: column;
          align-items: center; justify-content: center;
          gap: 12px;
          padding: 40px;
          text-align: center;
        }
        .empty-icon { font-size: 40px; opacity: 0.3; }
        .empty-title { font-size: 16px; color: rgba(201,169,110,0.4); font-family: 'Playfair Display', serif; }
        .empty-sub { font-size: 13px; color: rgba(201,169,110,0.25); }

        .message-row { display: flex; }
        .message-row.user { justify-content: flex-end; }
        .message-row.persona { justify-content: flex-start; }

        .message-bubble {
          max-width: 78%;
          padding: 12px 16px;
          border-radius: 18px;
          animation: messageIn 0.3s ease;
        }
        @keyframes messageIn {
          from { opacity: 0; transform: translateY(10px); }
          to { opacity: 1; transform: translateY(0); }
        }
        .message-bubble.user {
          background: linear-gradient(135deg, rgba(201,169,110,0.18), rgba(201,169,110,0.08));
          border: 1px solid rgba(201,169,110,0.25);
          border-bottom-right-radius: 4px;
        }
        .message-bubble.persona {
          background: rgba(255,255,255,0.04);
          border: 1px solid rgba(255,255,255,0.07);
          border-bottom-left-radius: 4px;
        }
        .typing-bubble { padding: 14px 16px; }

        .message-author {
          display: block;
          font-size: 11px;
          font-weight: 600;
          margin-bottom: 6px;
          letter-spacing: 0.04em;
        }
        .message-bubble.user .message-author { color: rgba(201,169,110,0.6); }
        .message-bubble.persona .message-author { color: rgba(148,163,184,0.7); }

        .message-text {
          color: #e2d5c0;
          font-size: 14.5px;
          line-height: 1.65;
          font-family: 'Crimson Pro', serif;
          font-size: 16px;
        }
        .message-time {
          display: block;
          font-size: 11px;
          color: rgba(255,255,255,0.2);
          margin-top: 6px;
          text-align: right;
        }

        /* Typing dots */
        .typing-dots { display: flex; gap: 5px; align-items: center; padding: 4px 0; }
        .typing-dots span {
          width: 8px; height: 8px;
          border-radius: 50%;
          background: rgba(201,169,110,0.6);
          animation: typingBounce 1.2s ease infinite;
        }
        .typing-dots span:nth-child(2) { animation-delay: 0.2s; }
        .typing-dots span:nth-child(3) { animation-delay: 0.4s; }
        @keyframes typingBounce {
          0%, 60%, 100% { transform: translateY(0); opacity: 0.4; }
          30% { transform: translateY(-8px); opacity: 1; }
        }

        /* Mic area */
        .mic-area {
          display: flex; flex-direction: column; align-items: center;
          gap: 8px;
          padding: 20px 16px;
          background: rgba(0,0,0,0.25);
          border-top: 1px solid rgba(201,169,110,0.08);
        }

        /* Wave visualization */
        .wave-container {
          display: flex; align-items: center; gap: 3px;
          height: 24px;
          opacity: 0;
          transition: opacity 0.3s;
        }
        .wave-container.active { opacity: 1; }
        .wave-bar {
          width: 3px;
          background: linear-gradient(to top, #c9a96e, #e8c97a);
          border-radius: 2px;
          height: 4px;
          animation: none;
        }
        .wave-container.active .wave-bar {
          animation: waveAnim 0.6s ease-in-out infinite alternate;
        }
        @keyframes waveAnim {
          from { height: 4px; }
          to { height: 20px; }
        }

        /* Mic button */
        .mic-button {
          position: relative;
          width: 80px; height: 80px;
          border-radius: 50%;
          border: none;
          cursor: pointer;
          font-size: 30px;
          display: flex; align-items: center; justify-content: center;
          transition: all 0.25s cubic-bezier(0.175, 0.885, 0.32, 1.275);
          outline: none;
        }
        .mic-button:not(:disabled):hover { transform: scale(1.08); }
        .mic-button:not(:disabled):active { transform: scale(0.95); }
        .mic-button:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

        .mic-button.idle {
          background: linear-gradient(135deg, #c9a96e, #92672e);
          box-shadow: 0 4px 24px rgba(201,169,110,0.3), 0 0 0 4px rgba(201,169,110,0.1);
        }
        .mic-button.listening {
          background: linear-gradient(135deg, #ef4444, #b91c1c);
          box-shadow: 0 4px 24px rgba(239,68,68,0.5), 0 0 0 4px rgba(239,68,68,0.15);
        }
        .mic-button.processing {
          background: linear-gradient(135deg, #f59e0b, #b45309);
          box-shadow: 0 4px 24px rgba(245,158,11,0.4), 0 0 0 4px rgba(245,158,11,0.1);
        }
        .mic-button.speaking {
          background: linear-gradient(135deg, #22c55e, #15803d);
          box-shadow: 0 4px 24px rgba(34,197,94,0.4), 0 0 0 4px rgba(34,197,94,0.1);
        }

        .mic-icon { position: relative; z-index: 1; }

        .mic-pulse {
          position: absolute;
          inset: -8px;
          border-radius: 50%;
          border: 2px solid rgba(239,68,68,0.5);
          animation: micPulse 1s ease-out infinite;
        }
        @keyframes micPulse {
          0% { transform: scale(1); opacity: 0.8; }
          100% { transform: scale(1.4); opacity: 0; }
        }

        .mic-label {
          font-size: 13px;
          color: rgba(201,169,110,0.6);
          font-weight: 500;
        }
        .mic-hint {
          font-size: 11px;
          color: rgba(201,169,110,0.25);
          letter-spacing: 0.03em;
        }

        /* ── Footer ── */
        .footer {
          display: flex; flex-direction: column; align-items: center; gap: 8px;
          padding: 16px;
          border-top: 1px solid rgba(201,169,110,0.08);
        }
        .footer-tech { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; justify-content: center; }
        .tech-badge {
          padding: 3px 10px;
          background: rgba(201,169,110,0.06);
          border: 1px solid rgba(201,169,110,0.15);
          border-radius: 20px;
          font-size: 11px;
          color: rgba(201,169,110,0.5);
          letter-spacing: 0.03em;
        }
        .tech-sep { color: rgba(201,169,110,0.2); }
        .footer-copy { font-size: 11px; color: rgba(201,169,110,0.2); }
        .ai-notice {
          margin-top: 10px;
          padding: 6px 10px;
          border: 1px solid rgba(201,169,110,0.18);
          border-radius: 8px;
          background: rgba(201,169,110,0.05);
          color: rgba(201,169,110,0.6);
          font-size: 11px;
          line-height: 1.4;
          text-align: center;
        }
      `}</style>
    </div>
  );
}
