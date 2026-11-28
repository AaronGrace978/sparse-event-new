/** Anything the queue can order: a time plus whatever payload the caller needs. */
export interface TimedEvent {
  readonly time: number;
}

type Sequenced<T> = T & { readonly sequence: number };

/**
 * Min-heap ordered by time, then by insertion order. Events with equal times
 * come out in the order they were pushed, so runs are deterministic.
 */
export class EventQueue<T extends TimedEvent> {
  private readonly items: Sequenced<T>[] = [];
  private sequence = 0;

  get length(): number {
    return this.items.length;
  }

  push(event: T): void {
    if (typeof event.time !== "number" || !Number.isFinite(event.time)) {
      throw new RangeError(`event time must be a finite number, got ${String(event.time)}`);
    }
    const item = { ...event, sequence: this.sequence++ } as Sequenced<T>;
    this.items.push(item);
    let index = this.items.length - 1;
    while (index > 0) {
      const parent = (index - 1) >> 1;
      const parentItem = this.items[parent]!;
      if (compare(parentItem, item) <= 0) break;
      this.items[index] = parentItem;
      index = parent;
    }
    this.items[index] = item;
  }

  pop(): Sequenced<T> | undefined {
    const first = this.items[0];
    const last = this.items.pop();
    if (first === undefined || last === undefined) return undefined;
    if (this.items.length) {
      let index = 0;
      while (true) {
        const left = index * 2 + 1;
        const right = left + 1;
        if (left >= this.items.length) break;
        let child = left;
        if (right < this.items.length && compare(this.items[right]!, this.items[left]!) < 0) child = right;
        if (compare(this.items[child]!, last) >= 0) break;
        this.items[index] = this.items[child]!;
        index = child;
      }
      this.items[index] = last;
    }
    return first;
  }
}

function compare(a: Sequenced<TimedEvent>, b: Sequenced<TimedEvent>): number {
  return a.time - b.time || a.sequence - b.sequence;
}
