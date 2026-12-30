// Files are read in the browser and never uploaded.
const MAX_BYTES = 15 * 1024 * 1024
export const ACCEPT = '.txt,.md,.docx,.pdf'

export async function readDocument(file: File): Promise<string> {
  if (file.size > MAX_BYTES) throw new Error('That file is over 15 MB. Paste the text instead.')
  const type = file.name.toLowerCase().split('.').pop()
  let text: string
  try {
    if (type === 'txt' || type === 'md') text = await file.text()
    else if (type === 'docx') {
      const module = await import('mammoth/mammoth.browser.min.js')
      const mammoth = (module as unknown as { default?: typeof module }).default ?? module
      text = (await mammoth.extractRawText({ arrayBuffer: await file.arrayBuffer() })).value
    } else if (type === 'pdf') {
      const { extractText, getDocumentProxy } = await import('unpdf')
      const pdf = await getDocumentProxy(new Uint8Array(await file.arrayBuffer()))
      const { text: pages } = await extractText(pdf, { mergePages: false })
      // Undo line wrapping and hyphenated line ends.
      text = pages.join('\n\n').replace(/(\p{L})-\n(\p{Ll})/gu, '$1$2').replace(/([^\n.!?:])\n(?!\n)/g, '$1 ')
    } else throw new Error('type')
  } catch (error) {
    if ((error as Error).message === 'type')
      throw new Error(type === 'doc' ? 'Old .doc files are not supported. Save it as .docx first.' : 'Use a .docx, .pdf, .txt or .md file.')
    if (/password/i.test(String(error))) throw new Error('That PDF is password protected. Paste the text instead.')
    throw new Error("We couldn't open that file. Paste the text instead.")
  }
  if (!text.trim())
    throw new Error(type === 'pdf' ? 'That PDF has no text in it, so it is probably a scan. Paste the text instead.' : 'That file is empty.')
  return text
}
