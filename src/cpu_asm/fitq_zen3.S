.intel_syntax noprefix

.section .rodata
.p2align 5
// Source dwords are [previous, current, next, unused] in both lanes.
// Fuse bswap(wc), the overlapping loads at byte offsets t-3, and
// bswap(state) into a single shuffle. Each result is little-endian.
.Lwindows:
    .byte 7,0,1,2, 6,7,0,1, 5,6,7,0, 4,5,6,7
    .byte 11,4,5,6, 10,11,4,5, 9,10,11,4, 8,9,10,11
.Lk0:
    .rept 2
    .long 0xa4b0a0d3, 0x56a38bfb, 0x67bc822d, 0xed744423
    .endr
.Lk1:
    .rept 2
    .long 0xca260199, 0xe0a3bae7, 0x30541ca5, 0x6764aa37
    .endr
.Lt4_words:
    .rept 4
    .byte 0,1,2,3
    .endr
    .rept 4
    .byte 4,5,6,7
    .endr
.Lt4_shifts:
    .long 0,2,4,6, 0,2,4,6
.Lt4_mask:
    .fill 8,4,0x03030303
.Lt5_words:
    // Select w0,w0,w1,w1 | w2,w2,w0,w1 from the broadcast.
    .byte 4,5,6,7, 4,5,6,7, 8,9,10,11, 8,9,10,11
    .byte 12,13,14,15, 12,13,14,15, 4,5,6,7, 8,9,10,11
.Lt5_shifts:
    .long 0,3,0,3, 0,3,6,7
.Lt5_mask:
    .fill 6,4,0x07070707
    .long 0x03030303, 0x01010101
.Lt5_extra_shifts:
    .long 32,32,32,32, 32,32,4,5
.Lt5_extra_mask:
    .long 0,0,0,0, 0,0,0x04040404,0x06060606
.Linterleave:
    .long 0,4,1,5, 2,6,3,7
.Lnibble:
    .long 0x0f0f0f0f
.Lones:
    .word 1

.text
// Eight consecutive steps produce two complete rows in ymm0.
.macro decode_pair bits, g
    .if \g == 0
        vmovdqu xmm0, [rdi]
        vpalignr xmm0, xmm0, [rdi + 48], 12
        vinserti128 ymm0, ymm0, xmm0, 1
    .else
        vbroadcasti128 ymm0, [rdi + 8*\g - 4]
    .endif
    vpshufb ymm0, ymm0, ymm4
    vpmulld ymm1, ymm0, [rip + .Lk0]
    vpmulld ymm0, ymm0, [rip + .Lk1]

    .if \bits == 4
        vpbroadcastq ymm2, [rdi + 64 + 8*\g]
        vpshufb ymm2, ymm2, [rip + .Lt4_words]
        vpsrlvd ymm2, ymm2, [rip + .Lt4_shifts]
        vpand ymm2, ymm2, [rip + .Lt4_mask]
        vpslld ymm2, ymm2, 2
    .else
        // Load [unused,w0,w1,w2] without reading past the last tile.
        // Steps 6 and 7 also need bits from w1 and w2 respectively.
        vbroadcasti128 ymm2, [rdi + 60 + 12*\g]
        vpshufb ymm3, ymm2, [rip + .Lt5_words]
        vpsrlvd ymm2, ymm2, [rip + .Lt5_extra_shifts]
        vpsrlvd ymm3, ymm3, [rip + .Lt5_shifts]
        vpand ymm2, ymm2, [rip + .Lt5_extra_mask]
        vpand ymm3, ymm3, [rip + .Lt5_mask]
        vpor ymm2, ymm2, ymm3
        vpslld ymm3, ymm2, 3
        vpsubb ymm2, ymm3, ymm2       // 7*f
    .endif

    vpsrld ymm3, ymm1, 4
    vpand ymm0, ymm0, ymm5
    vpand ymm1, ymm1, ymm5
    vpand ymm3, ymm3, ymm5
    vpaddb ymm0, ymm0, ymm1
    vpaddb ymm0, ymm0, ymm3
    .if \bits == 5
        vpslld ymm0, ymm0, 2          // c <= 45, no carry between bytes
    .endif
    vpaddb ymm0, ymm0, ymm2
.endm

.macro dot_pair bits, fp, g, acc
    decode_pair \bits, \g
    .if \fp
        vextracti128 xmm2, ymm0, 1
        vpmovzxbd ymm1, xmm0
        vpsrldq xmm0, xmm0, 8
        vpmovzxbd ymm3, xmm2
        vpsrldq xmm2, xmm2, 8
        vpmovzxbd ymm0, xmm0
        vpmovzxbd ymm2, xmm2
        vcvtdq2ps ymm1, ymm1
        vcvtdq2ps ymm3, ymm3
        vcvtdq2ps ymm0, ymm0
        vcvtdq2ps ymm2, ymm2
        vmulps ymm1, ymm1, ymm6
        vmulps ymm3, ymm3, ymm6
        vfmadd231ps ymm1, ymm0, ymm7
        vfmadd231ps ymm3, ymm2, ymm7
        vhaddps ymm0, ymm1, ymm3
        vaddps \acc, \acc, ymm0
    .elseif \bits == 4
        // Even x = -128 gives |pair| <= 2*57*128 < 32768.
        vpmaddubsw ymm0, ymm0, ymm7
        vpmaddwd ymm0, ymm0, ymm6
        vpaddd \acc, \acc, ymm0
    .else
        // A pair can reach 2*229*128. Widen before multiplying.
        vextracti128 xmm1, ymm0, 1
        vpmovzxbw ymm0, xmm0
        vpmovzxbw ymm1, xmm1
        vpmaddwd ymm0, ymm0, ymm7
        vpmaddwd ymm1, ymm1, ymm7
        vphaddd ymm0, ymm0, ymm1
        vpaddd \acc, \acc, ymm0
    .endif
.endm

// Sum four pairs of rows. Each 128-bit lane contains four partials
// for one row after the optional qword permutation.
.macro reduce_rows bits, fp, a, b, c, d, offset
    .if \fp || \bits == 5
        .irp v,\a,\b,\c,\d
            vpermq \v, \v, 0xd8
        .endr
    .endif
    .if \fp
        vhaddps ymm0, \a, \b
        vhaddps ymm1, \c, \d
        vhaddps ymm0, ymm0, ymm1
    .else
        vphaddd ymm0, \a, \b
        vphaddd ymm1, \c, \d
        vphaddd ymm0, ymm0, ymm1
    .endif
    vpermd ymm0, ymm2, ymm0
    vmovdqu [rcx + \offset], ymm0
.endm

// SysV leaf functions. rdi = tiles, rsi = x, edx = K, rcx = result.
.macro band name, bits, fp
    .p2align 5
    .globl \name
    .type \name, @function
\name:
    vmovdqa ymm4, [rip + .Lwindows]
    vpbroadcastd ymm5, [rip + .Lnibble]
    .if !\fp && \bits == 4
        vpbroadcastw ymm6, [rip + .Lones]
    .endif
    .irp v,ymm8,ymm9,ymm10,ymm11,ymm12,ymm13,ymm14,ymm15
        vpxor \v, \v, \v
    .endr
    .p2align 5
.Ltile\@:
    prefetcht0 [rdi + 32*\bits]
    prefetcht0 [rdi + 32*\bits + 64]
    .if \bits == 5
        prefetcht0 [rdi + 32*\bits + 128]
    .endif
    .if \fp
        vmovups ymm6, [rsi]
        vmovups ymm7, [rsi + 32]
        add rsi, 64
    .else
        .if \bits == 4
            vbroadcasti128 ymm7, [rsi]
        .else
            vpmovsxbw ymm7, [rsi]
        .endif
        add rsi, 16
    .endif
    dot_pair \bits, \fp, 0, ymm8
    dot_pair \bits, \fp, 1, ymm9
    dot_pair \bits, \fp, 2, ymm10
    dot_pair \bits, \fp, 3, ymm11
    dot_pair \bits, \fp, 4, ymm12
    dot_pair \bits, \fp, 5, ymm13
    dot_pair \bits, \fp, 6, ymm14
    dot_pair \bits, \fp, 7, ymm15
    add rdi, 32*\bits
    sub edx, 16
    jnz .Ltile\@

    vmovdqa ymm2, [rip + .Linterleave]
    reduce_rows \bits, \fp, ymm8, ymm9, ymm10, ymm11, 0
    reduce_rows \bits, \fp, ymm12, ymm13, ymm14, ymm15, 32
    vzeroupper
    ret
    .size \name, .-\name
.endm

band g4x_zen3_t4_band_a8,  4, 0
band g4x_zen3_t5_band_a8,  5, 0
band g4x_zen3_t4_band_f32, 4, 1
band g4x_zen3_t5_band_f32, 5, 1

// ============================================================================
// Multi-token Zen 3 AVX2 A8 band microkernels (2x and 4x)!
// Decode each 16x16 FITQ tile ONCE and accumulate 2 or 4 tokens simultaneously!
// SysV ABI: rdi = tiles, rsi = const int8_t* const* xs, edx = K, rcx = out[16*ntok]
// ============================================================================
.macro dot_pair_multi bits, ntok, g
    decode_pair \bits, \g
    .if \bits == 4
        vpmaddubsw ymm7, ymm0, ymm12
        vpmaddwd ymm7, ymm7, ymm6
        vpaddd ymm7, ymm7, [rsp + 0*256 + 32*\g]
        vmovdqa [rsp + 0*256 + 32*\g], ymm7

        vpmaddubsw ymm8, ymm0, ymm13
        vpmaddwd ymm8, ymm8, ymm6
        vpaddd ymm8, ymm8, [rsp + 1*256 + 32*\g]
        vmovdqa [rsp + 1*256 + 32*\g], ymm8
        .if \ntok == 4
            vpmaddubsw ymm9, ymm0, ymm14
            vpmaddwd ymm9, ymm9, ymm6
            vpaddd ymm9, ymm9, [rsp + 2*256 + 32*\g]
            vmovdqa [rsp + 2*256 + 32*\g], ymm9

            vpmaddubsw ymm10, ymm0, ymm15
            vpmaddwd ymm10, ymm10, ymm6
            vpaddd ymm10, ymm10, [rsp + 3*256 + 32*\g]
            vmovdqa [rsp + 3*256 + 32*\g], ymm10
        .endif
    .else
        // Widen 2 rows of u8 -> i16 ONCE, then multiply against all ntok x vectors!
        vextracti128 xmm1, ymm0, 1
        vpmovzxbw ymm0, xmm0
        vpmovzxbw ymm1, xmm1

        vpmaddwd ymm2, ymm0, ymm12
        vpmaddwd ymm3, ymm1, ymm12
        vphaddd ymm2, ymm2, ymm3
        vpaddd ymm2, ymm2, [rsp + 0*256 + 32*\g]
        vmovdqa [rsp + 0*256 + 32*\g], ymm2

        vpmaddwd ymm2, ymm0, ymm13
        vpmaddwd ymm3, ymm1, ymm13
        vphaddd ymm2, ymm2, ymm3
        vpaddd ymm2, ymm2, [rsp + 1*256 + 32*\g]
        vmovdqa [rsp + 1*256 + 32*\g], ymm2
        .if \ntok == 4
            vpmaddwd ymm2, ymm0, ymm14
            vpmaddwd ymm3, ymm1, ymm14
            vphaddd ymm2, ymm2, ymm3
            vpaddd ymm2, ymm2, [rsp + 2*256 + 32*\g]
            vmovdqa [rsp + 2*256 + 32*\g], ymm2

            vpmaddwd ymm2, ymm0, ymm15
            vpmaddwd ymm3, ymm1, ymm15
            vphaddd ymm2, ymm2, ymm3
            vpaddd ymm2, ymm2, [rsp + 3*256 + 32*\g]
            vmovdqa [rsp + 3*256 + 32*\g], ymm2
        .endif
    .endif
.endm

.macro reduce_tok_slot bits, t
    vmovdqa ymm8,  [rsp + \t*256 + 0]
    vmovdqa ymm9,  [rsp + \t*256 + 32]
    vmovdqa ymm10, [rsp + \t*256 + 64]
    vmovdqa ymm11, [rsp + \t*256 + 96]
    reduce_rows \bits, 0, ymm8, ymm9, ymm10, ymm11, 64*\t + 0
    vmovdqa ymm12, [rsp + \t*256 + 128]
    vmovdqa ymm13, [rsp + \t*256 + 160]
    vmovdqa ymm14, [rsp + \t*256 + 192]
    vmovdqa ymm15, [rsp + \t*256 + 224]
    reduce_rows \bits, 0, ymm12, ymm13, ymm14, ymm15, 64*\t + 32
.endm

.macro band_multi name, bits, ntok
    .p2align 5
    .globl \name
    .type \name, @function
\name:
    push rbp
    mov rbp, rsp
    and rsp, -32
    sub rsp, 256 * \ntok

    mov r8, [rsi]
    mov r9, [rsi + 8]
    .if \ntok == 4
        mov r10, [rsi + 16]
        mov r11, [rsi + 24]
    .endif

    vpxor ymm0, ymm0, ymm0
    xor eax, eax
.Lzero\@:
    vmovdqa [rsp + rax], ymm0
    vmovdqa [rsp + rax + 32], ymm0
    vmovdqa [rsp + rax + 64], ymm0
    vmovdqa [rsp + rax + 96], ymm0
    add eax, 128
    cmp eax, 256 * \ntok
    jb .Lzero\@

    vmovdqa ymm4, [rip + .Lwindows]
    vpbroadcastd ymm5, [rip + .Lnibble]
    .if \bits == 4
        vpbroadcastw ymm6, [rip + .Lones]
    .endif

    .p2align 5
.Ltilem\@:
    prefetcht0 [rdi + 32*\bits]
    prefetcht0 [rdi + 32*\bits + 64]
    .if \bits == 5
        prefetcht0 [rdi + 32*\bits + 128]
    .endif
    .if \bits == 4
        vbroadcasti128 ymm12, [r8]
        vbroadcasti128 ymm13, [r9]
        .if \ntok == 4
            vbroadcasti128 ymm14, [r10]
            vbroadcasti128 ymm15, [r11]
        .endif
    .else
        vpmovsxbw ymm12, [r8]
        vpmovsxbw ymm13, [r9]
        .if \ntok == 4
            vpmovsxbw ymm14, [r10]
            vpmovsxbw ymm15, [r11]
        .endif
    .endif
    add r8, 16
    add r9, 16
    .if \ntok == 4
        add r10, 16
        add r11, 16
    .endif

    dot_pair_multi \bits, \ntok, 0
    dot_pair_multi \bits, \ntok, 1
    dot_pair_multi \bits, \ntok, 2
    dot_pair_multi \bits, \ntok, 3
    dot_pair_multi \bits, \ntok, 4
    dot_pair_multi \bits, \ntok, 5
    dot_pair_multi \bits, \ntok, 6
    dot_pair_multi \bits, \ntok, 7

    add rdi, 32*\bits
    sub edx, 16
    jnz .Ltilem\@

    vmovdqa ymm2, [rip + .Linterleave]
    reduce_tok_slot \bits, 0
    reduce_tok_slot \bits, 1
    .if \ntok == 4
        reduce_tok_slot \bits, 2
        reduce_tok_slot \bits, 3
    .endif

    mov rsp, rbp
    pop rbp
    vzeroupper
    ret
    .size \name, .-\name
.endm

band_multi g4x_zen3_t4_band_a8_2x, 4, 2
band_multi g4x_zen3_t5_band_a8_2x, 5, 2
band_multi g4x_zen3_t4_band_a8_4x, 4, 4
band_multi g4x_zen3_t5_band_a8_4x, 5, 4

.section .note.GNU-stack,"",@progbits
