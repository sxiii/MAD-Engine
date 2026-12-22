#!/bin/sh
# Build the Alpine package (.apk) from a published release, in an Alpine container.
#
# The container is the point: the runner is Ubuntu, and `abuild` wants Alpine's apk-tools, its
# packaging conventions and its checksum discipline. Nothing is installed on the machine building it.
#
#   distribution/alpine/build.sh 0.2.0 out/
#
# VERSION defaults to the release the tree is tagged at; OUT defaults to `dist`.
#
# The package installs the *musl* binaries of the release (`mad-engine-vX-musl.tar.xz`), built by CI
# with `--target x86_64-unknown-linux-musl`. They are static-pie: nothing is linked against a libc,
# so there is no glibc floor to state and no `libc6` depends. What the package does need at run time
# is a Vulkan ICD and loader, which `depends` and `optdepends` name by hand — apk, like rpm and dpkg,
# cannot see the `dlopen`ed `libvulkan.so.1`.
set -e
cd "$(dirname "$0")"
VERSION="${1:-$(git describe --tags --abbrev=0 2>/dev/null | sed 's/^v//')}"
OUT="${2:-../../dist}"
[ -n "$VERSION" ] || {
    echo "usage: distribution/alpine/build.sh VERSION [OUTDIR]" >&2
    exit 2
}
RUNNER="${APK_RUNNER:-docker}"
command -v "$RUNNER" >/dev/null || {
    echo "no container runtime: install docker or podman, or set APK_RUNNER" >&2
    exit 1
}
mkdir -p "$OUT"
# abuild refuses to run as root, and the image is root by default: an unprivileged user does it
"$RUNNER" run --rm -v "$PWD":/src:ro -v "$OUT":/out -e VERSION="$VERSION" alpine:latest sh -euc '
    # sqlite-libs is not just a runtime dep: the abuild dependency tracer maps DT_NEEDED sonames
    # against the libraries installed in this container, so it needs libsqlite3.so.0 present to
    # resolve the soname the musl CLI carries (rusqlite session store) to a package name
    apk add --no-cache -q abuild curl tar sqlite-libs >/dev/null
    url="https://github.com/sxiii/MAD-Engine/releases/download/v${VERSION}/mad-engine-v${VERSION}-x86_64-musl.tar.xz"
    # a freshly created release can 404 intermittently while GitHub propagates its assets
    for try in 1 2 3 4 5 6; do
        curl -fsSLo /tmp/rel.tar.xz "$url" && break
        echo "release download failed, retry $try/6"; sleep 10
    done
    [ -f /tmp/rel.tar.xz ] || { echo "no release v$VERSION" >&2; exit 1; }
    sha=$(sha512sum /tmp/rel.tar.xz | cut -d " " -f1)

    adduser -D -G abuild builder
    mkdir -p /home/builder/packages/mad-engine
    chown -R builder /home/builder
    # abuild signs the package with a key; a throwaway one is fine, the apk installs untrusted
    su builder -c "abuild-keygen -a -n" >/dev/null
    # abuild signs the package and then indexes the repository it wrote to; indexing refuses an
    # apk it cannot verify, so the throwaway public key goes where apk looks for keys
    cp /home/builder/.config/abuild/*.rsa.pub /etc/apk/keys/
    # abuild insists on knowing who packed it; append to the conf keygen wrote, do not replace it:
    # the PACKAGER_PRIVKEY line in it is what makes abuild -r sign
    echo "PACKAGER=\"MAD-Engine contributors <https://github.com/sxiii/MAD-Engine/issues>\"" \
        >> /home/builder/.config/abuild/abuild.conf

    apkdir=/home/builder/packages/mad-engine
    cp /tmp/rel.tar.xz "$apkdir/mad-engine-v${VERSION}-x86_64-musl.tar.xz"
    chown builder "$apkdir/mad-engine-v${VERSION}-x86_64-musl.tar.xz"

    # the APKBUILD is generated, like the rpm spec: one file, one version, no drift between the two
    cat > "$apkdir/APKBUILD" <<EOF
pkgname=mad-engine
pkgver=$VERSION
pkgrel=0
# no maintainer field: abuild insists on an email address, and the project is addressed by its
# issue tracker, not by a mailbox. The PACKAGER in abuild.conf names the project all the same.
pkgdesc="Qwen4-35B-A3B inference engine for Radeon RDNA3"
url="https://github.com/sxiii/MAD-Engine"
arch="x86_64"
license="MIT"
depends="vulkan-loader sqlite-libs"
# the ICD for the card this runs on; optional so a machine without one still installs
optdepends="mesa-vulkan-ati: the RADV driver for Radeon RDNA3 and newer"
# the binaries are built elsewhere with symbols kept (a GPU hang is debugged from a coredump)
options="!strip !check"
source="mad-engine-v\$pkgver-x86_64-musl.tar.xz"
sha512sums="$sha  mad-engine-v\$pkgver-x86_64-musl.tar.xz"

package() {
    # the tarball has its files at the root, and abuild unpacks it into the source directory;
    # the build directory is not necessarily that one, so every path below is absolute
    install -Dm755 "\$srcdir"/mad-engine-server "\$pkgdir"/usr/bin/mad-engine-server
    install -Dm755 "\$srcdir"/mad-engine "\$pkgdir"/usr/bin/mad-engine
    install -Dm644 "\$srcdir"/LICENSE "\$pkgdir"/usr/share/licenses/\$pkgname/LICENSE
    install -Dm644 "\$srcdir"/THIRD-PARTY-NOTICES.md "\$pkgdir"/usr/share/doc/\$pkgname/THIRD-PARTY-NOTICES.md
}
EOF
    chown builder "$apkdir/APKBUILD"

    su builder -c "cd $apkdir && abuild -r"
    # abuild -r writes the package into the repository dir it just indexed
    pkg=$(find /home/builder/packages -name "mad-engine-$VERSION-r0.apk" | head -1)
    [ -n "$pkg" ] || { echo "no apk was built" >&2; exit 1; }
    cp "$pkg" /out/
    echo "built /out/$(basename "$pkg")"

    # install it and run it: the package is not done when it builds, it is done when it starts
    apk add --allow-untrusted --no-scripts "$pkg" >/dev/null
    mad-engine --version
    mad-engine-server --help >/dev/null && echo "mad-engine-server --help: ok"
'
ls -1 "$OUT"/mad-engine-"$VERSION"-r0.apk >/dev/null || {
    echo "the package is not in $OUT" >&2
    exit 1
}