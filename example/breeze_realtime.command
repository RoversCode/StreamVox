#!/bin/zsh
# 只加载独立的本地实时模型。回车播放，输入 /quit 结束。
set -eu
cd "${0:A:h}/.."
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if [[ ! -x .venv/bin/python ]]; then
    print -u2 "请先按照 docs/macos.md 准备 StreamVox 的 Python 环境。"
    exit 1
fi

# 仅本机试听套件带有六个虚构音色。传参、管道和普通源码安装都沿用 CLI 行为。
voices="$PWD/dist/breeze-realtime-macos/voices"
if (( $# == 0 )) && [[ -t 0 && -f "$voices/breeze-tts-2-gguf/design1/voice_manifest.json" ]]; then
    print 'StreamVox 24k Realtime Apple  ·  本地试听'
    print '  1  中文女声，明亮      4  英文男声，低沉'
    print '  2  中文男声，温暖      5  英文女声，轻快'
    print '  3  中文女声，柔和      6  英文男声，清亮'
    print '  0  不指定音色'
    while true; do
        print -n '选择音色，按回车默认 1 › '
        read -r choice || exit 0
        choice=${choice:-1}
        case "$choice" in
            0) break ;;
            [1-6])
                if [[ ! -f "$voices/breeze-tts-2-gguf/design$choice/voice_manifest.json" ]]; then
                    print -u2 '缺少此音色，请重新选择。'
                    continue
                fi
                set -- --voice-dir "$voices" --voice "design$choice"
                if [[ $choice == [4-6] ]]; then
                    print -n '用英文音色读中文时，是否开启普通话引导？[y/N] '
                    read -r answer || exit 0
                    if [[ $answer == [yY] ]]; then
                        set -- "$@" --mandarin
                    fi
                fi
                break ;;
            *) print -u2 '请输入 0 到 6 之间的数字。' ;;
        esac
    done
fi
exec .venv/bin/python -m streamvox.breeze_realtime live "$@"
