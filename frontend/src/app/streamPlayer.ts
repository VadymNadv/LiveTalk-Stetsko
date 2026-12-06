/**
 * Черга аудіо для потокової відповіді (STREAM_AUDIO на бекенді).
 *
 * Бекенд надсилає готові речення по одному (`audio_chunk`), а наприкінці — `audio_end`.
 * Програвання починається, коли в черзі є START_AFTER речень (поки звучать вони,
 * бекенд синтезує наступні), або раніше — якщо відповідь коротша і вже прийшов кінець.
 * Якщо наступне речення ще не готове — плеєр чекає на нього і продовжує сам.
 */

export const START_AFTER = 2;

type Callbacks = {
  onStart: () => void;   // пішов перший звук
  onSentence?: () => void; // почалося чергове речення (для запобіжника від зависань)
  onDone: () => void;    // усе програно (або нічого не прийшло)
  onBlocked: () => void; // браузер не дав грати без дотику
};

// HTMLAudioElement або заглушка в тестах
type AudioLike = Pick<HTMLAudioElement, 'src' | 'preload' | 'onended' | 'onerror' | 'play' | 'pause'>;

export class StreamPlayer {
  private queue: AudioLike[] = [];
  private pos = 0;               // скільки речень уже взяли на програвання
  private current: AudioLike | null = null;
  private started = false;
  private ended = false;
  private finished = true;
  private gen = 0;               // захист від запізнілих подій попередньої відповіді

  private cb: Callbacks;
  private makeAudio: () => AudioLike;

  constructor(cb: Callbacks, makeAudio: () => AudioLike = () => new Audio()) {
    this.cb = cb;
    this.makeAudio = makeAudio;
  }

  /** Нова відповідь: скинути все попереднє. */
  reset() {
    this.stop();
    this.finished = false;
  }

  get active() { return !this.finished; }

  add(url: string) {
    if (this.finished) return;
    const a = this.makeAudio();
    a.preload = 'auto'; // браузер завантажує наперед, поки грає попереднє речення
    a.src = url;
    this.queue.push(a);
    if (!this.started && this.queue.length >= START_AFTER) this.begin();
    else if (this.started && !this.current) this.next(); // чекали на це речення
  }

  end() {
    if (this.finished) return;
    this.ended = true;
    if (!this.started) {
      if (this.queue.length) this.begin();
      else this.finish();
    } else if (!this.current) this.finish();
  }

  /** Повторити після дотику, якщо браузер заблокував автоплей. */
  resume() {
    this.current?.play().catch(() => {});
  }

  stop() {
    this.gen++;
    if (this.current) {
      this.current.onended = this.current.onerror = null;
      this.current.pause();
    }
    this.queue = [];
    this.pos = 0;
    this.current = null;
    this.started = false;
    this.ended = false;
    this.finished = true;
  }

  private begin() {
    this.started = true;
    this.cb.onStart();
    this.next();
  }

  private next() {
    if (this.finished) return;
    if (this.pos >= this.queue.length) {
      this.current = null;
      if (this.ended) this.finish(); // інакше чекаємо наступного add()
      return;
    }
    const a = this.queue[this.pos++];
    const gen = this.gen;
    this.current = a;
    const go = () => { if (gen === this.gen && this.current === a) this.next(); };
    this.cb.onSentence?.();
    a.onended = go;
    a.onerror = go; // зіпсоване речення пропускаємо, а не зависаємо
    a.play().catch(err => {
      if (gen !== this.gen) return;
      if (err && (err as { name?: string }).name === 'NotAllowedError') this.cb.onBlocked();
      else go();
    });
  }

  private finish() {
    if (this.finished) return;
    this.finished = true;
    this.current = null;
    this.cb.onDone();
  }
}
