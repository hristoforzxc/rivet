import { build } from 'esbuild'
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises'

const out = '../rivet/static'
await mkdir(out, { recursive: true })
const result = await build({
  entryPoints: ['app.js'], outfile: `${out}/app.js`, bundle: true, minify: true,
  target: ['chrome110', 'edge110', 'firefox115'], charset: 'utf8', metafile: true,
  legalComments: 'none', banner: { js: '/*! Rivet · Third-party license texts: LICENSES.txt */' },
  logLevel: 'info'
})

const packages = new Set()
for (const path of Object.keys(result.metafile.inputs)) {
  const name = /^node_modules\/((?:@[^/]+\/)?[^/]+)/.exec(path)?.[1]
  if (name) packages.add(name)
}
for (const font of ['inter', 'jetbrains-mono']) {
  const pkg = `@fontsource-variable/${font}`
  packages.add(pkg)
  for (const subset of ['latin', 'cyrillic']) {
    const base = `${font}-${subset}`
    await copyFile(`node_modules/${pkg}/files/${base}-wght-normal.woff2`, `${out}/${base}.woff2`)
  }
}
const notices = new Map()
for (const pkg of [...packages].sort()) {
  const license = (await readFile(`node_modules/${pkg}/LICENSE`, 'utf8')).trim()
  notices.set(license, [...(notices.get(license) || []), pkg])
}
await writeFile(`${out}/LICENSES.txt`, [...notices].map(([text, names]) => `${names.join(', ')}\n\n${text}\n`).join('\n---\n\n'))
