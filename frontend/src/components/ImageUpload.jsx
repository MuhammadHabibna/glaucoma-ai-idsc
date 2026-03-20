import React, { useCallback, useState } from 'react';
import { motion } from 'framer-motion';

/**
 * Drag-and-drop image upload zone.
 * Props:
 *   file       - currently selected File
 *   onChange   - fn(File)
 *   label      - "Right Eye (OD)" | "Left Eye (OS)" | "Fundus Image"
 *   disabled   - bool
 */
export default function ImageUpload({ file, onChange, label = 'Fundus Image', disabled = false }) {
  const [dragging, setDragging] = useState(false);
  const inputId = `upload-${label.replace(/\s+/g, '-').toLowerCase()}`;

  const handleFiles = (files) => {
    const f = files?.[0];
    if (f && (f.type === 'image/jpeg' || f.type === 'image/png' || f.type === 'image/jpg')) {
      onChange(f);
    }
  };

  const onDrop = useCallback((e) => {
    e.preventDefault();
    setDragging(false);
    handleFiles(e.dataTransfer.files);
  }, []);

  const onDragOver = (e) => { e.preventDefault(); setDragging(true); };
  const onDragLeave = () => setDragging(false);

  const preview = file ? URL.createObjectURL(file) : null;

  return (
    <div className="flex flex-col gap-2">
      <label className="text-xs font-semibold text-medical-muted uppercase tracking-wider">{label}</label>
      <label
        htmlFor={inputId}
        onDrop={onDrop}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        className={`upload-zone min-h-[200px] relative overflow-hidden transition-all duration-300
          ${dragging ? 'border-accent bg-accent/5' : ''}
          ${disabled ? 'opacity-50 cursor-not-allowed' : ''}
        `}
      >
        {preview ? (
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            className="absolute inset-0"
          >
            <img
              src={preview}
              alt="Preview"
              className="w-full h-full object-cover rounded-2xl"
            />
            <div className="absolute inset-0 bg-gradient-to-t from-black/60 to-transparent rounded-2xl" />
            <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between">
              <span className="text-xs text-white font-medium truncate max-w-[70%]">{file.name}</span>
              <button
                type="button"
                onClick={(e) => { e.stopPropagation(); e.preventDefault(); onChange(null); }}
                className="text-white/70 hover:text-white text-xs bg-black/40 px-2 py-1 rounded-lg"
              >
                Remove
              </button>
            </div>
          </motion.div>
        ) : (
          <div className="flex flex-col items-center gap-3 p-8 text-center">
            <motion.div
              animate={{ y: dragging ? -4 : 0 }}
              transition={{ type: 'spring', stiffness: 300 }}
              className="w-14 h-14 rounded-full flex items-center justify-center"
              style={{ background: 'rgba(56,189,248,0.1)' }}
            >
              <svg className="w-7 h-7 text-accent" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5}
                  d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
              </svg>
            </motion.div>
            <div>
              <p className="text-sm font-medium text-medical-text">
                {dragging ? 'Drop to upload' : 'Drag & drop or click to upload'}
              </p>
              <p className="text-xs text-medical-muted mt-1">JPEG, PNG • Retinal fundus image</p>
            </div>
          </div>
        )}
        <input
          id={inputId}
          type="file"
          accept="image/jpeg,image/png,image/jpg"
          className="sr-only"
          disabled={disabled}
          onChange={(e) => handleFiles(e.target.files)}
        />
      </label>
    </div>
  );
}
