/* tslint:disable */
/* eslint-disable */

export class WasmDsp {
    free(): void;
    [Symbol.dispose](): void;
    constructor(whitener_bytes: Uint8Array | number[], input_unit: string, n_samples: number);
    process_window(window: Float32Array | number[], sample_rate: number): Float32Array;
    push_sample(sample: Float32Array | number[]): void;
    set_poly_bounds(poly_lo: number, poly_hi: number): void;
    window(): Float32Array | undefined;
    window_ready(): boolean;
    with_channels(channels: string[]): void;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_wasmdsp_free: (a: number, b: number) => void;
    readonly wasmdsp_new: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly wasmdsp_process_window: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly wasmdsp_push_sample: (a: number, b: number, c: number) => [number, number];
    readonly wasmdsp_set_poly_bounds: (a: number, b: number, c: number) => void;
    readonly wasmdsp_window: (a: number) => [number, number];
    readonly wasmdsp_window_ready: (a: number) => number;
    readonly wasmdsp_with_channels: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __externref_drop_slice: (a: number, b: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
