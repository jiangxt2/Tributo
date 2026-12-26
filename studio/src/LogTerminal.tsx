import { useEffect, useImperativeHandle, useRef, type Ref } from "react";
import { Terminal } from "@xterm/xterm";
import { FitAddon } from "@xterm/addon-fit";
import { SearchAddon, type ISearchOptions, type ISearchResultChangeEvent } from "@xterm/addon-search";
import "@xterm/xterm/css/xterm.css";

export type LogControls = { move: (direction: number) => void };
type Props = {
  ref: Ref<LogControls>;
  rows: { id: number; message: string }[];
  query: string;
  matchCase: boolean;
  follow: boolean;
  wrap: boolean;
  focus?: number;
  onResults: (result: ISearchResultChangeEvent) => void;
  onFollow: (enabled: boolean) => void;
  onJump: (id: undefined) => void;
};

const decorations = {
  matchBackground: "#ae830c",
  matchBorder: "#ffe698",
  matchOverviewRuler: "#ae830c",
  activeMatchBackground: "#c25c08",
  activeMatchBorder: "#ffab52",
  activeMatchColorOverviewRuler: "#c25c08",
};

function open(host: HTMLDivElement, props: { current: Props }) {
  const term = new Terminal({
    linkHandler: { activate: () => {} },
    disableStdin: true,
    convertEol: true,
    cursorBlink: false,
    allowProposedApi: true,
    fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
    fontSize: 14,
    lineHeight: 1.35,
    scrollback: 100000,
    minimumContrastRatio: 4.5,
  });
  const fit = new FitAddon();
  const search = new SearchAddon();
  term.loadAddon(fit);
  term.loadAddon(search);
  const applyTheme = () => {
    const style = getComputedStyle(host);
    const background = style.getPropertyValue("--surface").trim() || "#fafafa";
    term.options.theme = {
      background,
      cursor: background,
      foreground: style.getPropertyValue("--text").trim() || "#262626",
      selectionBackground: "#ed9b3580",
    };
  };
  applyTheme();
  term.open(host);
  const observer = new MutationObserver(applyTheme);
  const studio = host.closest(".studio");
  if (studio) observer.observe(studio, { attributes: true, attributeFilter: ["data-theme"] });
  const system = window.matchMedia("(prefers-color-scheme: dark)");
  system.addEventListener("change", applyTheme);

  let previous: Props["rows"] = [];
  let writing = false;
  let disposed = false;
  let width = 0;
  let searchPending = false;
  let generation = 0;
  const layout = () => {
    const size = fit.proposeDimensions();
    if (!size || !Number.isFinite(size.rows) || !Number.isFinite(size.cols) || !size.rows || !size.cols) return;
    if (props.current.wrap) fit.fit();
    else term.resize(Math.max(size.cols, Math.min(width, 2048)), size.rows);
  };
  const resize = new ResizeObserver(layout);
  resize.observe(host);
  const options = (): ISearchOptions => ({ caseSensitive: props.current.matchCase, decorations });
  search.onDidChangeResults((event) => props.current.onResults(event));
  function move(direction: number) {
    const { query } = props.current;
    if (!query || writing) return;
    if (direction < 0) search.findPrevious(query, options());
    else search.findNext(query, options());
  }
  function find() {
    searchPending = writing;
    if (writing) return;
    search.clearDecorations();
    term.clearSelection();
    if (props.current.query) move(1);
    else props.current.onResults({ resultCount: 0, resultIndex: -1 });
  }
  term.onScroll((position) => {
    const { follow, query, onFollow } = props.current;
    if (!writing && follow && !query && position < term.buffer.active.baseY) onFollow(false);
  });

  function position() {
    if (writing) return;
    const { follow, query, focus, onJump, rows } = props.current;
    if (focus !== undefined) {
      // A logical log line can occupy several terminal rows after reflow.
      let index = rows.findIndex((row) => row.id === focus);
      const buffer = term.buffer.active;
      for (let i = 0; i < buffer.length; i++) {
        if (!buffer.getLine(i)?.isWrapped && index-- === 0) {
          term.scrollToLine(i);
          break;
        }
      }
      onJump(undefined);
    } else if (follow && !query) term.scrollToBottom();
  }

  function write(rows: Props["rows"]) {
    // The log stream is append-only. A changed filter can replace the visible prefix.
    const append = previous.length > 0 && previous.length <= rows.length && previous.every((row, i) => row === rows[i]);
    const reset = !append && previous.length > 0;
    const added = append ? rows.slice(previous.length) : rows;
    previous = rows;
    if (append && !added.length) return;
    const top = append ? term.buffer.active.viewportY : 0;
    const ticket = ++generation;
    writing = true;
    if (!append) {
      search.clearDecorations();
      width = 0;
    }
    for (const row of added) width = Math.max(width, row.message.length + 1);
    layout();
    // Queue the reset with the text so a filter change cannot race an earlier write.
    term.write((reset ? "\x1bc" : "") + added.map((row) => row.message).join(""), () => {
      if (disposed || generation !== ticket) return;
      writing = false;
      if (!props.current.follow || props.current.query) term.scrollToLine(top);
      if (!append || searchPending) find();
      position();
    });
  }
  return {
    write,
    layout,
    position,
    move,
    find,
    dispose() {
      disposed = true;
      resize.disconnect();
      observer.disconnect();
      system.removeEventListener("change", applyTheme);
      term.dispose();
    },
  };
}

export default function LogTerminal(props: Props) {
  const host = useRef<HTMLDivElement>(null);
  const latest = useRef(props);
  const viewer = useRef<ReturnType<typeof open> | null>(null);
  useImperativeHandle(props.ref, () => ({ move: (direction) => viewer.current?.move(direction) }), []);
  useEffect(() => {
    latest.current = props;
  });
  useEffect(() => {
    const instance = open(host.current!, latest);
    viewer.current = instance;
    return () => {
      viewer.current = null;
      instance.dispose();
    };
  }, []);
  useEffect(() => viewer.current?.write(props.rows), [props.rows]);
  useEffect(() => viewer.current?.layout(), [props.wrap]);
  useEffect(() => viewer.current?.find(), [props.query, props.matchCase]);
  useEffect(() => viewer.current?.position(), [props.focus, props.follow, props.query]);
  return <div className="log-terminal" ref={host} />;
}
