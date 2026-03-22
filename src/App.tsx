import React, { useState, useRef, useEffect } from 'react';
import { Upload, Image as ImageIcon, Download, Loader2, AlertCircle, FileText, SlidersHorizontal, CheckCircle2 } from 'lucide-react';
import { GoogleGenAI, Type } from '@google/genai';
import * as pdfjsLib from 'pdfjs-dist';
import pdfWorkerSrc from 'pdfjs-dist/build/pdf.worker.mjs?url';
import JSZip from 'jszip';
import { jsPDF } from 'jspdf';

// Initialize PDF.js worker
pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerSrc;

// Initialize Gemini API
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

type BoundingBox = {
  ymin: number;
  xmin: number;
  ymax: number;
  xmax: number;
};

type ProcessedResult = {
  url: string;
  hasHandwriting: boolean;
};

const resizeImageForAPI = (dataUrl: string, maxSize: number = 1536): Promise<string> => {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      let { width, height } = img;
      if (width > maxSize || height > maxSize) {
        if (width > height) {
          height = Math.round((height * maxSize) / width);
          width = maxSize;
        } else {
          width = Math.round((width * maxSize) / height);
          height = maxSize;
        }
      } else {
        resolve(dataUrl);
        return;
      }
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext('2d');
      if (!ctx) { resolve(dataUrl); return; }
      ctx.drawImage(img, 0, 0, width, height);
      resolve(canvas.toDataURL('image/jpeg', 0.8));
    };
    img.onerror = () => reject(new Error('Failed to load image for resizing'));
    img.src = dataUrl;
  });
};

export default function App() {
  const [selectedImages, setSelectedImages] = useState<string[]>([]);
  const [processedImages, setProcessedImages] = useState<(ProcessedResult | null)[]>([]);
  const [isProcessing, setIsProcessing] = useState(false);
  const [processingProgress, setProcessingProgress] = useState({ current: 0, total: 0 });
  const [error, setError] = useState<string | null>(null);
  const [isLoadingFile, setIsLoadingFile] = useState(false);
  const [fileLoadProgress, setFileLoadProgress] = useState({ current: 0, total: 0 });
  const [sensitivity, setSensitivity] = useState<number>(50);
  const [isOriginalPdf, setIsOriginalPdf] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileUpload = async (files: File[]) => {
    setIsLoadingFile(true);
    setError(null);
    setFileLoadProgress({ current: 0, total: 0 });
    try {
      const newImages: string[] = [];
      const fileItems: any[] = [];
      let totalPagesToLoad = 0;
      
      // First pass: calculate total pages and parse PDFs once
      for (let i = 0; i < files.length; i++) {
        const file = files[i];
        if (file.type === 'application/pdf') {
          const arrayBuffer = await file.arrayBuffer();
          const pdf = await pdfjsLib.getDocument({ data: arrayBuffer }).promise;
          totalPagesToLoad += pdf.numPages;
          fileItems.push({ type: 'pdf', pdf });
        } else if (file.type.startsWith('image/')) {
          totalPagesToLoad += 1;
          fileItems.push({ type: 'image', file });
        }
      }

      if (fileItems.length === 0) {
        setError('対応しているファイル（画像またはPDF）が見つかりませんでした。');
        setIsLoadingFile(false);
        return;
      }

      setFileLoadProgress({ current: 0, total: totalPagesToLoad });
      let currentLoaded = 0;

      const hasPdf = fileItems.some(item => item.type === 'pdf');
      if (hasPdf) {
        setIsOriginalPdf(true);
      } else if (files.length === 1 && selectedImages.length === 0) {
        setIsOriginalPdf(false);
      }

      // Second pass: render pages and read images
      for (const item of fileItems) {
        if (item.type === 'pdf') {
          const pdf = item.pdf;
          for (let j = 1; j <= pdf.numPages; j++) {
            const page = await pdf.getPage(j);
            // Use a higher scale for better quality
            const viewport = page.getViewport({ scale: 2.0 });
            const canvas = document.createElement('canvas');
            canvas.width = viewport.width;
            canvas.height = viewport.height;
            const ctx = canvas.getContext('2d');
            if (ctx) {
              await page.render({ canvasContext: ctx, viewport }).promise;
              newImages.push(canvas.toDataURL('image/jpeg', 0.8));
            }
            currentLoaded++;
            setFileLoadProgress({ current: currentLoaded, total: totalPagesToLoad });
          }
        } else if (item.type === 'image') {
          await new Promise<void>((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => {
              newImages.push(reader.result as string);
              currentLoaded++;
              setFileLoadProgress({ current: currentLoaded, total: totalPagesToLoad });
              resolve();
            };
            reader.onerror = reject;
            reader.readAsDataURL(item.file);
          });
        }
      }
      
      setSelectedImages(prev => [...prev, ...newImages]);
      setProcessedImages(prev => [...prev, ...new Array(newImages.length).fill(null)]);
    } catch (err: any) {
      console.error('Error loading file:', err);
      setError('ファイルの読み込みに失敗しました。');
    } finally {
      setIsLoadingFile(false);
    }
  };

  const onFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (files && files.length > 0) {
      handleFileUpload(Array.from(files));
    }
    // Reset input value so the same files can be selected again
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const files = e.dataTransfer.files;
    if (files && files.length > 0) {
      handleFileUpload(Array.from(files));
    }
  };

  const processSingleImage = async (imgSrc: string, currentSensitivity: number): Promise<ProcessedResult> => {
    // Resize image for API to prevent payload too large errors and speed up processing
    const resizedDataUrl = await resizeImageForAPI(imgSrc, 1536);
    const base64Data = resizedDataUrl.split(',')[1];
    const mimeType = resizedDataUrl.match(/data:(.*?);base64/)?.[1] || 'image/jpeg';

    const sensitivityInstruction = currentSensitivity > 70 
      ? "Be highly sensitive. Detect ALL possible handwritten text, hand-drawn diagrams, tiny notes, faint scribbles, and signatures."
      : currentSensitivity < 30 
      ? "Be very conservative. Only detect large, clear, and obvious handwritten text and diagrams."
      : "Detect clear handwritten text, hand-drawn diagrams, notes, and signatures.";

    const apiCall = ai.models.generateContent({
      model: 'gemini-3.1-pro-preview',
      contents: [
        {
          inlineData: {
            data: base64Data,
            mimeType: mimeType,
          },
        },
        {
          text: `Analyze this image and find ALL handwritten text AND hand-drawn diagrams/illustrations. Ignore printed text, printed diagrams, straight printed lines, DOTTED LINES (点線), ANSWER BOXES (解答欄), and other non-handwritten elements.
${sensitivityInstruction}
Return a JSON object with a "boxes" array representing the bounding boxes of the handwritten text and hand-drawn diagrams.
CRITICAL INSTRUCTIONS FOR BOUNDING BOXES:
1. Make the boxes EXTREMELY TIGHT around the handwriting and hand-drawn lines.
2. Output MANY SMALL boxes (e.g., character by character or word by word) rather than grouping large areas together. This is crucial to avoid covering nearby printed text or dotted lines.
3. DO NOT include printed text, dotted lines, or answer box lines inside the boxes. If handwriting touches a printed line, make the box as small as possible to minimize overlap.
Each object in the array must have:
- ymin: Top edge (0-1000)
- xmin: Left edge (0-1000)
- ymax: Bottom edge (0-1000)
- xmax: Right edge (0-1000)`,
        },
      ],
      config: {
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            boxes: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  ymin: { type: Type.INTEGER, description: 'Top edge coordinate (0-1000)' },
                  xmin: { type: Type.INTEGER, description: 'Left edge coordinate (0-1000)' },
                  ymax: { type: Type.INTEGER, description: 'Bottom edge coordinate (0-1000)' },
                  xmax: { type: Type.INTEGER, description: 'Right edge coordinate (0-1000)' },
                },
                required: ['ymin', 'xmin', 'ymax', 'xmax'],
              },
            },
          },
          required: ['boxes'],
        },
      },
    });

    const timeoutPromise = new Promise<any>((_, reject) => 
      setTimeout(() => reject(new Error("APIリクエストがタイムアウトしました。画像が複雑すぎるか、サーバーが混雑しています。")), 60000)
    );

    const response = await Promise.race([apiCall, timeoutPromise]);

    let jsonStr = response.text?.trim() || '{"boxes":[]}';
    if (jsonStr.startsWith('```')) {
      jsonStr = jsonStr.replace(/^```(?:json)?\n/, '').replace(/\n```$/, '');
    }
    
    let boundingBoxes: BoundingBox[] = [];
    try {
      const parsed = JSON.parse(jsonStr);
      boundingBoxes = parsed.boxes || [];
    } catch (e) {
      console.error("Failed to parse JSON:", jsonStr);
    }

    if (boundingBoxes.length === 0) {
      return { url: imgSrc, hasHandwriting: false }; // No handwritten text found
    }

    const maskedUrl = await applyMasks(imgSrc, boundingBoxes);
    return { url: maskedUrl, hasHandwriting: true };
  };

  const processImages = async () => {
    if (selectedImages.length === 0) return;

    setIsProcessing(true);
    setError(null);
    setProcessingProgress({ current: 0, total: selectedImages.length });

    try {
      const newProcessedImages = [...processedImages];
      for (let i = 0; i < selectedImages.length; i++) {
        if (newProcessedImages[i] !== null) continue; // Skip already processed
        setProcessingProgress({ current: i + 1, total: selectedImages.length });
        const result = await processSingleImage(selectedImages[i], sensitivity);
        newProcessedImages[i] = result;
        setProcessedImages([...newProcessedImages]); // Update state to show progress
      }
    } catch (err: any) {
      console.error('Error processing image:', err);
      setError(err.message || '処理中にエラーが発生しました。もう一度お試しください。');
    } finally {
      setIsProcessing(false);
    }
  };

  const applyMasks = (imgSrc: string, boxes: BoundingBox[]): Promise<string> => {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const canvas = canvasRef.current;
        if (!canvas) {
          reject(new Error('Canvas not found'));
          return;
        }

        canvas.width = img.width;
        canvas.height = img.height;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) {
          reject(new Error('Failed to get 2D context'));
          return;
        }

        // Draw original image
        ctx.drawImage(img, 0, 0);
        
        const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        const data = imageData.data;

        const getPixel = (px: number, py: number) => {
          px = Math.max(0, Math.min(canvas.width - 1, Math.floor(px)));
          py = Math.max(0, Math.min(canvas.height - 1, Math.floor(py)));
          const idx = (py * canvas.width + px) * 4;
          return [data[idx], data[idx+1], data[idx+2]];
        };

        // Apply masks
        boxes.forEach((box) => {
          // Convert normalized coordinates (0-1000) to pixel coordinates
          const x = (box.xmin / 1000) * img.width;
          const y = (box.ymin / 1000) * img.height;
          const width = ((box.xmax - box.xmin) / 1000) * img.width;
          const height = ((box.ymax - box.ymin) / 1000) * img.height;

          // Extremely tight padding
          const pad = 1;
          const drawX = Math.floor(Math.max(0, x - pad));
          const drawY = Math.floor(Math.max(0, y - pad));
          const drawW = Math.floor(Math.min(img.width - drawX, width + pad * 2));
          const drawH = Math.floor(Math.min(img.height - drawY, height + pad * 2));

          // Sample perimeter to find the true paper color
          const perimeterPixels: {r: number, g: number, b: number, l: number}[] = [];
          
          for (let px = drawX; px <= drawX + drawW; px += 2) {
             const p1 = getPixel(px, drawY - 2);
             perimeterPixels.push({r: p1[0], g: p1[1], b: p1[2], l: p1[0]+p1[1]+p1[2]});
             const p2 = getPixel(px, drawY + drawH + 2);
             perimeterPixels.push({r: p2[0], g: p2[1], b: p2[2], l: p2[0]+p2[1]+p2[2]});
          }
          for (let py = drawY; py <= drawY + drawH; py += 2) {
             const p1 = getPixel(drawX - 2, py);
             perimeterPixels.push({r: p1[0], g: p1[1], b: p1[2], l: p1[0]+p1[1]+p1[2]});
             const p2 = getPixel(drawX + drawW + 2, py);
             perimeterPixels.push({r: p2[0], g: p2[1], b: p2[2], l: p2[0]+p2[1]+p2[2]});
          }
          
          // Sort by lightness descending (lightest first)
          perimeterPixels.sort((a, b) => b.l - a.l);
          
          // Discard top 10% (glare/noise) and bottom 40% (intersecting lines/text)
          const startIndex = Math.floor(perimeterPixels.length * 0.1);
          const endIndex = Math.floor(perimeterPixels.length * 0.6);
          const validPixels = perimeterPixels.slice(startIndex, endIndex);
          
          let bgR = 0, bgG = 0, bgB = 0;
          if (validPixels.length > 0) {
            for (let i = 0; i < validPixels.length; i++) {
              bgR += validPixels[i].r;
              bgG += validPixels[i].g;
              bgB += validPixels[i].b;
            }
            bgR = Math.round(bgR / validPixels.length);
            bgG = Math.round(bgG / validPixels.length);
            bgB = Math.round(bgB / validPixels.length);
          } else {
            bgR = 255; bgG = 255; bgB = 255;
          }

          const bgLightness = (bgR + bgG + bgB) / 3;
          
          // Pass 1: Identify ink pixels
          const isInk = new Uint8Array(drawW * drawH);
          for (let py = 0; py < drawH; py++) {
            for (let px = 0; px < drawW; px++) {
              const idx = ((drawY + py) * canvas.width + (drawX + px)) * 4;
              const r = data[idx];
              const g = data[idx+1];
              const b = data[idx+2];
              const lightness = (r + g + b) / 3;
              
              const colorDiff = Math.abs(r - bgR) + Math.abs(g - bgG) + Math.abs(b - bgB);
              
              // Lower threshold to catch faint pencil marks and thin lines
              if (bgLightness - lightness > 8 || colorDiff > 20) {
                isInk[py * drawW + px] = 1;
              }
            }
          }

          // Pass 2: Dilate and replace
          for (let py = 0; py < drawH; py++) {
            for (let px = 0; px < drawW; px++) {
              let replace = false;
              // Check 3x3 neighborhood (dilation) to catch faint edges without destroying nearby printed text
              for (let dy = -1; dy <= 1; dy++) {
                for (let dx = -1; dx <= 1; dx++) {
                  const ny = py + dy;
                  const nx = px + dx;
                  if (ny >= 0 && ny < drawH && nx >= 0 && nx < drawW) {
                    if (isInk[ny * drawW + nx]) {
                      replace = true;
                      break;
                    }
                  }
                }
                if (replace) break;
              }

              if (replace) {
                const idx = ((drawY + py) * canvas.width + (drawX + px)) * 4;
                // Replace with background color, adding a little noise to match paper
                const noise = (Math.random() - 0.5) * 6;
                data[idx] = Math.min(255, Math.max(0, bgR + noise));
                data[idx+1] = Math.min(255, Math.max(0, bgG + noise));
                data[idx+2] = Math.min(255, Math.max(0, bgB + noise));
              }
            }
          }
        });

        ctx.putImageData(imageData, 0, 0);
        resolve(canvas.toDataURL('image/jpeg', 0.9));
      };
      img.onerror = () => reject(new Error('Failed to load image for processing'));
      img.src = imgSrc;
    });
  };

  const handleDownload = async () => {
    const completedImages = processedImages.filter(img => img !== null) as ProcessedResult[];
    if (completedImages.length === 0) return;

    if (isOriginalPdf) {
      // Output as PDF
      let pdf: jsPDF | null = null;

      for (let i = 0; i < completedImages.length; i++) {
        const imgData = completedImages[i].url;
        
        // Get image dimensions
        const img = new Image();
        await new Promise((resolve) => {
          img.onload = resolve;
          img.src = imgData;
        });

        const orientation = img.width > img.height ? 'landscape' : 'portrait';
        
        if (i === 0) {
          pdf = new jsPDF({
            orientation: orientation,
            unit: 'px',
            format: [img.width, img.height]
          });
        } else {
          pdf!.addPage([img.width, img.height], orientation);
        }
        
        pdf!.addImage(imgData, 'JPEG', 0, 0, img.width, img.height);
      }

      if (pdf) {
        pdf.save('processed_document.pdf');
      }
    } else {
      // Output as Image(s)
      if (completedImages.length === 1) {
        const link = document.createElement('a');
        link.href = completedImages[0].url;
        link.download = 'processed_image.jpg';
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
      } else {
        const zip = new JSZip();
        completedImages.forEach((img, index) => {
          const base64Data = img.url.split(',')[1];
          zip.file(`processed_page_${index + 1}.jpg`, base64Data, { base64: true });
        });
        const content = await zip.generateAsync({ type: 'blob' });
        const link = document.createElement('a');
        link.href = URL.createObjectURL(content);
        link.download = 'processed_images.zip';
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
      }
    }
  };

  const hasUnprocessed = processedImages.some(img => img === null);
  const hasProcessed = processedImages.some(img => img !== null);

  return (
    <div className="min-h-screen bg-neutral-50 text-neutral-900 font-sans">
      {/* Header */}
      <header className="bg-white border-b border-neutral-200 sticky top-0 z-10">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 bg-indigo-600 rounded-lg flex items-center justify-center">
              <ImageIcon className="w-5 h-5 text-white" />
            </div>
            <h1 className="text-xl font-semibold tracking-tight">手書き文字消しゴム</h1>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="space-y-8">
          
          {/* Introduction */}
          <section className="text-center max-w-2xl mx-auto space-y-4">
            <h2 className="text-3xl font-medium tracking-tight">手書き文字を瞬時に消去</h2>
            <p className="text-neutral-500">
              印刷された文字、図表、手書き文字が混在する画像やPDFをアップロードしてください。
              AIが手書き部分だけを検出して消去し、元のレイアウトを保持します。
            </p>
          </section>

          {/* Progress Area */}
          {(isLoadingFile || isProcessing) && (
            <section className="max-w-3xl mx-auto bg-white p-6 rounded-2xl border border-indigo-100 shadow-sm">
              <div className="flex items-center gap-4 mb-4">
                <Loader2 className="w-6 h-6 text-indigo-600 animate-spin" />
                <h3 className="text-lg font-medium text-neutral-900">
                  {isLoadingFile ? 'ファイルを準備しています...' : 'AIが手書き文字を解析・消去しています...'}
                </h3>
              </div>
              
              {/* Progress Bar */}
              <div className="w-full bg-neutral-100 rounded-full h-2.5 mb-2 overflow-hidden">
                <div 
                  className="bg-indigo-600 h-2.5 rounded-full transition-all duration-300 ease-out" 
                  style={{ 
                    width: isLoadingFile && fileLoadProgress.total > 0 
                      ? `${(fileLoadProgress.current / fileLoadProgress.total) * 100}%` 
                      : isProcessing && processingProgress.total > 0
                      ? `${(processingProgress.current / processingProgress.total) * 100}%`
                      : '100%' 
                  }}
                ></div>
              </div>
              <p className="text-sm text-neutral-500 text-right font-medium">
                {isLoadingFile && fileLoadProgress.total > 0 
                  ? `PDFを展開中 (${fileLoadProgress.current} / ${fileLoadProgress.total} ページ)` 
                  : isProcessing && processingProgress.total > 0
                  ? `処理中 (${processingProgress.current} / ${processingProgress.total} ページ)`
                  : 'お待ちください...'}
              </p>
            </section>
          )}

          {/* Success Area */}
          {!isLoadingFile && !isProcessing && hasProcessed && !hasUnprocessed && (
            <section className="max-w-3xl mx-auto bg-emerald-50 p-4 rounded-2xl border border-emerald-200 shadow-sm flex items-center gap-3">
              <CheckCircle2 className="w-6 h-6 text-emerald-600" />
              <p className="text-emerald-800 font-medium">すべての処理が完了しました。結果をダウンロードできます。</p>
            </section>
          )}

          {/* Upload Area */}
          {selectedImages.length === 0 && !isLoadingFile && (
            <section 
              className="max-w-3xl mx-auto border-2 border-dashed border-neutral-300 rounded-2xl bg-white p-12 text-center hover:bg-neutral-50 transition-colors cursor-pointer relative"
              onDragOver={(e) => e.preventDefault()}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
            >
              <input 
                type="file" 
                ref={fileInputRef} 
                onChange={onFileInputChange} 
                accept="image/*,application/pdf" 
                multiple
                className="hidden" 
              />
              <div className="w-16 h-16 bg-indigo-50 rounded-full flex items-center justify-center mx-auto mb-4">
                <Upload className="w-8 h-8 text-indigo-600" />
              </div>
              <h3 className="text-lg font-medium mb-2">クリックまたは画像/PDFをドラッグ＆ドロップ</h3>
              <p className="text-sm text-neutral-500">JPG, PNG, WebP, PDFに対応</p>
            </section>
          )}

          {/* Error Message */}
          {error && (
            <div className="max-w-3xl mx-auto bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-xl flex items-start gap-3">
              <AlertCircle className="w-5 h-5 mt-0.5 shrink-0" />
              <p className="text-sm">{error}</p>
            </div>
          )}

          {/* Workspace */}
          {selectedImages.length > 0 && (
            <section className="space-y-6">
              {/* Controls */}
              <div className="flex flex-col gap-4 bg-white p-4 rounded-2xl border border-neutral-200 shadow-sm sticky top-20 z-10">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <button
                    onClick={() => {
                      setSelectedImages([]);
                      setProcessedImages([]);
                      setError(null);
                    }}
                    className="px-4 py-2 text-sm font-medium text-neutral-600 hover:text-neutral-900 transition-colors"
                  >
                    別のファイルを選択
                  </button>
                  
                  <div className="flex items-center gap-3">
                    {hasUnprocessed && (
                      <button
                        onClick={processImages}
                        disabled={isProcessing}
                        className="flex items-center gap-2 px-6 py-2.5 bg-indigo-600 text-white text-sm font-medium rounded-xl hover:bg-indigo-700 transition-colors disabled:opacity-70 disabled:cursor-not-allowed"
                      >
                        {isProcessing ? (
                          <>
                            <Loader2 className="w-4 h-4 animate-spin" />
                            処理中... ({processingProgress.current}/{processingProgress.total})
                          </>
                        ) : (
                          '手書き文字を消去'
                        )}
                      </button>
                    )}
                    
                    {hasProcessed && (
                      <button
                        onClick={handleDownload}
                        className="flex items-center gap-2 px-6 py-2.5 bg-neutral-900 text-white text-sm font-medium rounded-xl hover:bg-neutral-800 transition-colors"
                      >
                        <Download className="w-4 h-4" />
                        {isOriginalPdf ? 'PDFとしてダウンロード' : (processedImages.length > 1 ? 'すべての結果をダウンロード (ZIP)' : '結果をダウンロード')}
                      </button>
                    )}
                  </div>
                </div>

                {/* Parameters */}
                {!isProcessing && hasUnprocessed && (
                  <div className="pt-4 border-t border-neutral-100 flex items-center gap-4">
                    <div className="flex items-center gap-2 text-sm font-medium text-neutral-700">
                      <SlidersHorizontal className="w-4 h-4" />
                      検出感度:
                    </div>
                    <input 
                      type="range" 
                      min="0" 
                      max="100" 
                      value={sensitivity} 
                      onChange={(e) => setSensitivity(Number(e.target.value))}
                      className="flex-1 max-w-xs accent-indigo-600"
                    />
                    <span className="text-sm text-neutral-500 w-12">{sensitivity}%</span>
                    <span className="text-xs text-neutral-400 ml-2">
                      {sensitivity > 70 ? '(高: 小さなメモや薄い文字も検出)' : sensitivity < 30 ? '(低: はっきりした文字のみ検出)' : '(標準)'}
                    </span>
                  </div>
                )}
              </div>

              {/* Image List */}
              <div className="space-y-12">
                {selectedImages.map((originalImg, index) => (
                  <div key={index} className="grid grid-cols-1 lg:grid-cols-2 gap-6 border-b border-neutral-200 pb-12 last:border-0">
                    {/* Original */}
                    <div className="space-y-3">
                      <h3 className="text-sm font-medium text-neutral-500 uppercase tracking-wider">
                        元のファイル {selectedImages.length > 1 ? `(ページ ${index + 1})` : ''}
                      </h3>
                      <div className="bg-neutral-200 rounded-2xl overflow-hidden border border-neutral-200 flex items-center justify-center min-h-[300px]">
                        <img 
                          src={originalImg} 
                          alt={`Original page ${index + 1}`} 
                          className="max-w-full max-h-[70vh] object-contain"
                          referrerPolicy="no-referrer"
                        />
                      </div>
                    </div>

                    {/* Result */}
                    <div className="space-y-3">
                      <h3 className="text-sm font-medium text-neutral-500 uppercase tracking-wider">
                        処理結果 {selectedImages.length > 1 ? `(ページ ${index + 1})` : ''}
                      </h3>
                      <div className="bg-neutral-200 rounded-2xl overflow-hidden border border-neutral-200 flex items-center justify-center min-h-[300px] relative">
                        {isProcessing && processingProgress.current === index + 1 ? (
                          <div className="absolute inset-0 bg-white/80 backdrop-blur-sm flex flex-col items-center justify-center gap-4 z-10">
                            <Loader2 className="w-8 h-8 text-indigo-600 animate-spin" />
                            <p className="text-sm font-medium text-neutral-600 animate-pulse">手書き文字を解析・消去しています...</p>
                          </div>
                        ) : null}
                        
                        {processedImages[index] ? (
                          <div className="relative w-full h-full flex flex-col items-center justify-center">
                            <img 
                              src={processedImages[index]!.url} 
                              alt={`Processed page ${index + 1}`} 
                              className="max-w-full max-h-[70vh] object-contain"
                              referrerPolicy="no-referrer"
                            />
                            {!processedImages[index]!.hasHandwriting && (
                              <div className="absolute bottom-4 bg-neutral-900/80 text-white px-4 py-2 rounded-lg text-sm font-medium shadow-lg backdrop-blur-sm">
                                手書き文字は検出されませんでした
                              </div>
                            )}
                          </div>
                        ) : (
                          <div className="text-neutral-400 text-sm flex flex-col items-center gap-2">
                            {isProcessing && processingProgress.current < index + 1 ? (
                              <>
                                <Loader2 className="w-8 h-8 opacity-50 animate-spin" />
                                <p>順番待ち...</p>
                              </>
                            ) : (
                              <>
                                <ImageIcon className="w-8 h-8 opacity-50" />
                                <p>ここに処理結果が表示されます</p>
                              </>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}
        </div>
      </main>

      {/* Hidden canvas for processing */}
      <canvas ref={canvasRef} className="hidden" />
    </div>
  );
}

