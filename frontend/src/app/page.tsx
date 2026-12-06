'use client';
import { useState, useRef, useEffect, useCallback } from 'react';
import { StreamPlayer } from './streamPlayer';

type Status = 'idle' | 'listening' | 'processing' | 'speaking';
type Message = { id: number; role: 'user' | 'persona'; text: string };

// NEXT_PUBLIC_BACKEND_URL: не задано — http://localhost:8000 (розробка);
// "same-origin" або порожньо — той самий адрес, що й сторінка (Docker: усе за одним Caddy з HTTPS).
const ENV_BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL;
const BACKEND_URL =
  ENV_BACKEND_URL === undefined ? 'http://localhost:8000'
  : ENV_BACKEND_URL && ENV_BACKEND_URL !== 'same-origin' ? ENV_BACKEND_URL
  : typeof window !== 'undefined' ? window.location.origin : '';
const WS_URL = `${BACKEND_URL.replace(/^http/, 'ws')}/ws`;
const API_URL = `${BACKEND_URL}/api`;
// Яка постать на сторінці: frontend/.env.local → NEXT_PUBLIC_PERSONA_ID=shevchenko
const PERSONA_ID = process.env.NEXT_PUBLIC_PERSONA_ID || 'stetsko';

const TYPE_SPEED = 42; // символів за секунду, «друкарська машинка» для відповідей

// Захист для музею: поки йде відповідь, сторінка не реагує ні на що
const COOLDOWN_MS = 1500;      // ще трохи «заморожено» після відповіді — щоб не тиснули одразу знову
const WATCHDOG_MS = 90_000;    // якщо відповідь «застрягла» без жодних подій — розморозити
const MIN_RECORD_MS = 600;     // коротші натискання — випадкові, не надсилаємо
const MAX_RECORD_MS = 20_000;  // довше — зупиняємо запис самі

type Persona = {
  id: string;
  name: string;
  short_name: string | null;
  short_name_genitive: string | null;
  years: string;
  role: string | null;
  quote: string | null;
  quote_author: string | null;
  suggestions: string[] | null;
  photo_url: string | null;
  clips?: string[]; // німі кліпи портрета для потокового голосу (STREAM_AUDIO)
};

function base64ToBlob(base64: string, mime: string): Blob {
  const bytes = atob(base64);
  const arr = new Uint8Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) arr[i] = bytes.charCodeAt(i);
  return new Blob([arr], { type: mime });
}

// «Ярослав Стецько» -> «Я. Стецько», як у стенограмі
function transcriptName(name: string): string {
  const parts = name.trim().split(/\s+/);
  if (parts.length < 2) return name;
  return `${parts[0][0]}. ${parts[parts.length - 1]}`;
}

// статуси бекенду приходять з емодзі на початку — у стенограмі вони зайві
function cleanStatus(text: string): string {
  return text.replace(/^[^\p{L}\p{N}«"]+/u, '').trim();
}

function prefersReducedMotion(): boolean {
  return typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/** Відповідь «друкується», поки готується голос. Клік — показати одразу. */
function TypedText({ text, animate }: { text: string; animate: boolean }) {
  const [shown, setShown] = useState(animate && !prefersReducedMotion() ? 0 : text.length);

  useEffect(() => {
    if (shown >= text.length) return;
    const t = setTimeout(() => setShown(s => Math.min(text.length, s + 1)), 1000 / TYPE_SPEED);
    return () => clearTimeout(t);
  }, [shown, text.length]);

  const done = shown >= text.length;
  return (
    <span className="typed" onClick={() => setShown(text.length)}>
      {text.slice(0, shown)}
      {!done && <span className="caret" aria-hidden />}
      {!done && <span className="sr-only">{text}</span>}
    </span>
  );
}

function MicIcon() {
  return (
    <svg viewBox="0 0 24 24" width="34" height="34" aria-hidden>
      <rect x="8.5" y="2.5" width="7" height="12" rx="3.5" fill="currentColor" />
      <path d="M5 11.5a7 7 0 0 0 14 0M12 18.5v3M8.5 21.5h7" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}

export default function ZhyvaIstoriya() {
  const [status, setStatus] = useState<Status>('idle');
  const [statusMsg, setStatusMsg] = useState('');
  const [messages, setMessages] = useState<Message[]>([]);
  const [photoUrl, setPhotoUrl] = useState<string | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [clipUrl, setClipUrl] = useState<string | null>(null); // німий кліп, поки звучить потоковий голос
  const [cooldown, setCooldown] = useState(false);
  const [isConnected, setIsConnected] = useState(false);
  const [persona, setPersona] = useState<Persona | null>(null);
  const [personaName, setPersonaName] = useState('');

  const wsRef = useRef<WebSocket | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const videoRef = useRef<HTMLVideoElement>(null);
  const transcriptRef = useRef<HTMLDivElement>(null);
  const nextId = useRef(0);
  const statusRef = useRef<Status>('idle');
  const stopRequested = useRef(false); // кнопку відпустили раніше, ніж мікрофон увімкнувся
  const clipsRef = useRef<string[]>([]);
  const playerRef = useRef<StreamPlayer | null>(null);
  const lastActivity = useRef(0);       // для запобіжника: коли востаннє щось відбувалось
  const recordStart = useRef(0);
  const recordTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const busyRef = useRef(false);
  const touch = () => { lastActivity.current = Date.now(); };
  statusRef.current = status;

  const addMessage = (role: Message['role'], text: string) =>
    setMessages(prev => [...prev, { id: nextId.current++, role, text }]);

  // Опис постаті (ім'я, роки, фото, підказки) — з бекенду, personas/<id>.json
  useEffect(() => {
    fetch(`${API_URL}/personas/${PERSONA_ID}`)
      .then(r => (r.ok ? r.json() : Promise.reject(r.status)))
      .then((p: Persona) => {
        setPersona(p);
        document.title = `Жива історія — ${p.name}`;
        setPersonaName(prev => prev || p.name);
        if (p.photo_url) setPhotoUrl(`${BACKEND_URL}${p.photo_url}`);
        clipsRef.current = (p.clips || []).map(c => `${BACKEND_URL}${c}`);
      })
      .catch(() => setStatusMsg(`Постать «${PERSONA_ID}» не знайдена на сервері. Перевірте NEXT_PUBLIC_PERSONA_ID.`));
  }, []);

  useEffect(() => {
    transcriptRef.current?.scrollTo({ top: transcriptRef.current.scrollHeight, behavior: 'smooth' });
  }, [messages, status]);

  const finishSpeaking = () => {
    setStatus('idle');
    setStatusMsg('');
    setVideoUrl(null);
    setClipUrl(null);
    setCooldown(true);
    setTimeout(() => setCooldown(false), COOLDOWN_MS);
  };

  // випадковий кліп, по змозі не той самий, що щойно грав
  const pickClip = (current: string | null = null): string | null => {
    const clips = clipsRef.current;
    if (!clips.length) return null;
    const pool = clips.length > 1 ? clips.filter(c => c !== current) : clips;
    return pool[Math.floor(Math.random() * pool.length)];
  };

  // Потоковий голос: речення приходять по одному, грати починаємо з двох готових
  if (!playerRef.current) {
    playerRef.current = new StreamPlayer({
      onStart: () => {
        touch();
        setStatus('speaking');
        setStatusMsg('');
        setClipUrl(pickClip());
      },
      onSentence: touch,
      onDone: finishSpeaking,
      onBlocked: () => setStatusMsg('Торкніться портрета, щоб увімкнути звук'),
    });
  }
  useEffect(() => () => playerRef.current?.stop(), []);

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;
    const ws = new WebSocket(`${WS_URL}/${PERSONA_ID}`);
    wsRef.current = ws;

    ws.onopen = () => { setIsConnected(true); setStatusMsg(''); };

    ws.onmessage = (event) => {
      touch();
      const data = JSON.parse(event.data);
      switch (data.type) {
        case 'greeting':
          setPersonaName(data.persona);
          addMessage('persona', data.text);
          setStatus('idle');
          break;
        case 'status':
          setStatusMsg(cleanStatus(data.message));
          break;
        case 'transcription':
          addMessage('user', data.text);
          break;
        case 'response_text':
          addMessage('persona', data.text);
          break;
        case 'video':
          if (data.url || data.video) {
            const url = data.url || data.video;
            setVideoUrl(url);
            setStatus('speaking');
            setStatusMsg('');
            setTimeout(() => {
              const v = videoRef.current;
              if (!v) return;
              v.src = url;
              v.load();
              v.play().catch(() => setStatusMsg('Торкніться портрета, щоб увімкнути звук'));
              v.onended = finishSpeaking;
            }, 50);
          }
          break;
        case 'audio':
          if (data.url || data.audio) {
            const url = data.url || URL.createObjectURL(base64ToBlob(data.audio, 'audio/wav'));
            const audio = new Audio(url);
            setStatus('speaking');
            setStatusMsg('');
            audio.play().catch(console.error);
            audio.onended = finishSpeaking;
          }
          break;
        case 'audio_chunk':
          if (data.url) playerRef.current?.add(data.url);
          break;
        case 'audio_end':
          playerRef.current?.end();
          break;
        case 'response_text_only':
          setStatus('idle');
          setStatusMsg('Голос зараз недоступний — відповідь лише текстом.');
          break;
        case 'error':
          playerRef.current?.stop();
          setClipUrl(null);
          setStatus('idle');
          setStatusMsg(cleanStatus(data.message));
          break;
      }
    };

    ws.onclose = () => {
      playerRef.current?.stop();
      setClipUrl(null);
      setIsConnected(false);
      setStatus('idle');
      setStatusMsg("Немає зв'язку з сервером. Оновіть сторінку (F5).");
    };
    ws.onerror = () => setStatusMsg("Не вдалося з'єднатися з сервером. Чи запущено бекенд?");
  }, []);

  useEffect(() => {
    const t = setTimeout(() => connect(), 100);
    return () => clearTimeout(t);
  }, [connect]);

  const startRecording = async () => {
    if (statusRef.current !== 'idle' || busyRef.current || !isConnected) return;
    statusRef.current = 'listening';
    stopRequested.current = false;
    setStatus('listening');
    setStatusMsg('');
    try {
      // шумоподавлення й автопідсилення браузера — у галасливому залі Whisper чує краще
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      const recorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
      mediaRecorderRef.current = recorder;
      audioChunksRef.current = [];
      recorder.ondataavailable = (e) => { if (e.data.size > 0) audioChunksRef.current.push(e.data); };
      recorder.onstop = () => {
        stream.getTracks().forEach(t => t.stop());
        if (recordTimer.current) clearTimeout(recordTimer.current);
        if (Date.now() - recordStart.current < MIN_RECORD_MS) {
          // випадкове коротке натискання — нічого не надсилаємо
          setStatus('idle');
          setStatusMsg('Утримуйте кнопку, поки говорите, і відпустіть наприкінці.');
          return;
        }
        const blob = new Blob(audioChunksRef.current, { type: 'audio/webm' });
        const reader = new FileReader();
        reader.onload = () => {
          const base64 = (reader.result as string).split(',')[1];
          playerRef.current?.reset(); // нова відповідь — нова черга речень
          wsRef.current?.send(JSON.stringify({ type: 'audio', audio: base64 }));
          touch();
          statusRef.current = 'processing';
          setStatus('processing');
        };
        reader.readAsDataURL(blob);
      };
      recorder.start();
      recordStart.current = Date.now();
      recordTimer.current = setTimeout(() => { if (recorder.state === 'recording') recorder.stop(); }, MAX_RECORD_MS);
      if (stopRequested.current) recorder.stop();
    } catch {
      setStatus('idle');
      setStatusMsg('Браузер не дав доступу до мікрофона. Дозвольте його в адресному рядку.');
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current?.state === 'recording') mediaRecorderRef.current.stop();
    else if (statusRef.current === 'listening') stopRequested.current = true;
  };

  const askText = (text: string) => {
    if (statusRef.current !== 'idle' || busyRef.current || !isConnected) return;
    playerRef.current?.reset();
    wsRef.current?.send(JSON.stringify({ type: 'text', text }));
    touch();
    statusRef.current = 'processing';
    setStatus('processing');
    setStatusMsg('');
  };

  // Пробіл — та сама кнопка запису (зручно на кіоску з клавіатурою)
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (busyRef.current) { e.preventDefault(); e.stopPropagation(); return; } // під час відповіді — жодних клавіш
      if (e.code !== 'Space' || e.repeat) return;
      if ((e.target as HTMLElement)?.closest('button, input, textarea')) return;
      e.preventDefault();
      startRecording();
    };
    const up = (e: KeyboardEvent) => {
      if (e.code !== 'Space') return;
      e.preventDefault();
      stopRecording();
    };
    window.addEventListener('keydown', down, true);
    window.addEventListener('keyup', up, true);
    return () => { window.removeEventListener('keydown', down, true); window.removeEventListener('keyup', up, true); };
  });

  // Кіоск: без контекстного меню (довге натискання на сенсорі) і без перетягування картинок
  useEffect(() => {
    const block = (e: Event) => e.preventDefault();
    window.addEventListener('contextmenu', block);
    window.addEventListener('dragstart', block);
    return () => { window.removeEventListener('contextmenu', block); window.removeEventListener('dragstart', block); };
  }, []);

  // Запобіжник: якщо відповідь зависла (обірвався звук, бекенд мовчить) — розморозити
  useEffect(() => {
    if (status !== 'processing' && status !== 'speaking') return;
    const t = setInterval(() => {
      if (Date.now() - lastActivity.current < WATCHDOG_MS) return;
      playerRef.current?.stop();
      finishSpeaking();
      setStatusMsg('Відповідь не надійшла. Спробуйте запитати ще раз.');
    }, 5000);
    return () => clearInterval(t);
  }, [status]);

  const isRecording = status === 'listening';
  const isProcessing = status === 'processing';
  const isSpeaking = status === 'speaking';
  // «заморожено»: відповідь готується, звучить або щойно закінчилась
  const busy = isProcessing || isSpeaking || cooldown;
  busyRef.current = busy;
  const shortName = persona?.short_name || personaName.split(' ').slice(-1)[0] || '';
  const speaker = transcriptName(personaName || persona?.name || '');
  const lastPersonaId = [...messages].reverse().find(m => m.role === 'persona')?.id;
  const visitorAsked = messages.some(m => m.role === 'user');
  const awaitingText = isProcessing && messages[messages.length - 1]?.role === 'user';
  // «Діяч ОУН · Голова АБН» -> «Діяч ОУН, голова АБН»
  const role = persona?.role?.split(/\s·\s/).map((s, i) => (i ? s[0].toLowerCase() + s.slice(1) : s)).join(', ');

  const hint = (() => {
    if (statusMsg) return statusMsg;
    if (!isConnected) return "З'єднуюся з сервером…";
    if (isRecording) return 'Слухаю. Відпустіть, коли договорите.';
    if (isProcessing) return `${shortName} обмірковує відповідь…`;
    if (isSpeaking) return `Говорить ${shortName}`;
    return 'Утримуйте кнопку або пробіл і поставте запитання.';
  })();

  return (
    <div className={`page ${busy ? 'is-busy' : ''}`}>
      {/* Під час відповіді — прозора «шторка» над усією сторінкою: дотики нікуди не доходять.
          Дотик лише повторює спробу ввімкнути звук, якщо браузер його заблокував. */}
      {busy && (
        <div
          className="freeze"
          aria-hidden
          onClick={() => { videoRef.current?.play().catch(() => {}); playerRef.current?.resume(); }}
          onTouchEnd={(e) => { e.preventDefault(); videoRef.current?.play().catch(() => {}); playerRef.current?.resume(); }}
        />
      )}
      {/* ── Постать ── */}
      <aside className="sitter">
        <p className="project">Жива історія</p>

        <figure className={`print ${isRecording ? 'is-recording' : ''} ${isSpeaking ? 'is-speaking' : ''}`}>
          <div className="print-image" onClick={() => { videoRef.current?.play(); playerRef.current?.resume(); }}>
            {photoUrl && <img src={photoUrl} alt={personaName} className="print-media" />}
            {videoUrl && <video ref={videoRef} className="print-media print-video" playsInline autoPlay onTimeUpdate={touch} />}
            {clipUrl && !videoUrl && (
              <video
                key={clipUrl}
                src={clipUrl}
                className="print-media print-video"
                muted
                playsInline
                autoPlay
                onEnded={(e) => {
                  const next = pickClip(clipUrl);
                  if (next && next !== clipUrl) setClipUrl(next);
                  else { e.currentTarget.currentTime = 0; e.currentTarget.play().catch(() => {}); }
                }}
              />
            )}
            {!photoUrl && !videoUrl && !clipUrl && <div className="print-empty" />}
          </div>
          {isRecording && <span className="stamp">Запис</span>}
        </figure>

        <div className="caption">
          <h1 className="name">{personaName || persona?.name || ' '}</h1>
          {persona?.years && <p className="years">{persona.years}</p>}
          {role && <p className="role">{role}</p>}
        </div>

        <p className="notice">
          Це цифрова реконструкція. Голос, образ і відповіді створює штучний інтелект на основі
          матеріалів музею — це не справжні слова{persona?.short_name_genitive ? ` ${persona.short_name_genitive}` : ''}.
          Відповіді можуть містити неточності.
        </p>
      </aside>

      {/* ── Стенограма ── */}
      <main className="sheet">
        <header className="sheet-head">
          <h2 className="sheet-title">Стенограма розмови</h2>
          <span className={`link ${isConnected ? 'up' : 'down'}`}>
            {isConnected ? "на зв'язку" : "немає зв'язку"}
          </span>
        </header>

        <div ref={transcriptRef} className="transcript" aria-live="polite">
          {messages.map(m => (
            <p key={m.id} className={`line ${m.role}`}>
              <span className="who">{m.role === 'user' ? 'Ви' : speaker}:</span>{' '}
              {m.role === 'persona'
                ? <TypedText text={m.text} animate={m.id === lastPersonaId} />
                : m.text}
            </p>
          ))}

          {awaitingText && (
            <p className="line persona pending">
              <span className="who">{speaker}:</span> <span className="caret" aria-hidden />
            </p>
          )}

          {!visitorAsked && !!persona?.suggestions?.length && (
            <div className="suggest">
              <p className="suggest-intro">Можна запитати, наприклад:</p>
              <ul>
                {persona.suggestions.map(s => (
                  <li key={s}>
                    <button type="button" onClick={() => askText(s)} disabled={busy || status !== 'idle' || !isConnected}>
                      {s}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>

        <footer className="controls">
          <button
            type="button"
            className={`mic ${status}`}
            onMouseDown={startRecording}
            onMouseUp={stopRecording}
            onMouseLeave={stopRecording}
            onTouchStart={(e) => { e.preventDefault(); startRecording(); }}
            onTouchEnd={stopRecording}
            disabled={!isConnected || busy}
            aria-label={isRecording ? 'Відпустіть, щоб надіслати запитання' : 'Утримуйте, щоб поставити запитання голосом'}
          >
            <MicIcon />
          </button>
          <p className={`hint ${statusMsg ? 'is-message' : ''}`} role="status">{hint}</p>
        </footer>
      </main>
    </div>
  );
}
