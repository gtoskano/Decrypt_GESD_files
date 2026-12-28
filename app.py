"""Olimpo Recovery — GUI local, Windows/Linux (Beta Fase 4)."""
import base64
import io
import os
import queue
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image
from advanced_recovery import native_capabilities
from engine import Settings, VERSION, collect, run, suitable

BG = '#f0f4fa'
INK = '#142942'
BLUE = '#176ba0'
OK_FG = '#0f6a3b'
WARN_FG = '#9a5400'
MUTED_FG = '#4e6378'


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Olimpo Recovery • GESD (0.6.1 RC)')
        self.geometry('1040x680')
        self.minsize(820, 480)
        self.configure(bg=BG)
        self.files = []
        self.row_results = {}
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.busy = False
        self.last = None
        self._preview_photo = None
        self.dest = tk.StringVar()
        self.width = tk.StringVar(value='1242')
        self.channels = tk.StringVar(value='3')
        self.quality = tk.StringVar(value='0')
        self.ffmpeg = tk.StringVar()
        self.faad = tk.StringVar()
        self.untrunc = tk.StringVar()
        self.max_mib = tk.StringVar(value='256')
        self.max_advanced_seconds = tk.StringVar(value='45')
        self.reference_dir = tk.StringVar()
        self.backup_dir = tk.StringVar()
        self.source_roots = set()
        self.resume_dir = tk.StringVar()
        self.advanced_mode = tk.BooleanVar(value=True)
        self.save_experimental = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value='Selecciona uno o varios archivos .gesd o una carpeta de origen.')
        self.num = tk.StringVar(value='0 archivos')
        self.preview_badge = tk.StringVar(value='Vista previa')
        self.preview_info = tk.StringVar(value='Selecciona una imagen recuperada en la lista para previsualizarla.')

        self.style = ttk.Style(self)
        self.style.theme_use('clam')
        self.style.configure('TFrame', background=BG)
        self.style.configure('TLabel', background=BG, foreground=INK, font=('Segoe UI', 10))
        self.style.configure('TCheckbutton', background=BG, foreground=INK, font=('Segoe UI', 10))
        self.style.configure('TButton', font=('Segoe UI', 10), padding=6)
        self.style.configure('Primary.TButton', background=BLUE, foreground='white', font=('Segoe UI', 11, 'bold'), padding=9)
        self.style.map('Primary.TButton', background=[('disabled', '#a3b7c8'), ('active', '#125782')])
        self.style.configure('Treeview', rowheight=26, font=('Segoe UI', 9))
        self.style.configure('Treeview.Heading', font=('Segoe UI', 9, 'bold'))

        header = tk.Frame(self, bg=INK)
        header.pack(fill='x')
        tk.Label(header, text='OLIMPO  /  RECOVERY', font=('Segoe UI', 19, 'bold'), fg='white', bg=INK).pack(anchor='w', padx=18, pady=(6, 0))
        tk.Label(
            header,
            text=f'Recuperación local de archivos GESD (PNG, JPG/JPEG, M4A, MP4)  •  Versión {VERSION}',
            font=('Segoe UI', 9),
            fg='#afc9e2',
            bg=INK,
        ).pack(anchor='w', padx=19, pady=(1, 6))

        body = ttk.Frame(self, padding=(14, 6))
        body.pack(fill='both', expand=True)

        top = ttk.Frame(body)
        top.pack(fill='x', pady=(0, 4))
        ttk.Label(top, text='1. Archivos cifrados (.gesd)', font=('Segoe UI', 11, 'bold')).pack(side='left')
        ttk.Label(top, textvariable=self.num).pack(side='right')

        bar = ttk.Frame(body)
        bar.pack(fill='x', pady=(0, 5))
        self.controls = []
        for label, cmd in [
            ('Agregar archivos', self.add_files),
            ('Agregar carpeta de origen', self.add_folder),
            ('Quitar seleccionados', self.remove),
            ('Vaciar lista', self.clear),
        ]:
            b = ttk.Button(bar, text=label, command=cmd)
            b.pack(side='left', padx=(0, 6))
            self.controls.append(b)

        ttk.Label(body, text='2. Carpeta de destino', font=('Segoe UI', 11, 'bold')).pack(anchor='w', pady=(3, 2))
        dest = ttk.Frame(body)
        dest.pack(fill='x')
        e = ttk.Entry(dest, textvariable=self.dest)
        e.pack(side='left', fill='x', expand=True)
        self.controls.append(e)
        b = ttk.Button(dest, text='Examinar…', command=self.choose_dest)
        b.pack(side='left', padx=(8, 0))
        self.controls.append(b)

        opt = ttk.Frame(body)
        opt.pack(fill='x', pady=(5, 3))
        self.adv_check = ttk.Checkbutton(
            opt,
            text='Recuperación avanzada experimental (Fase 3/4: DHT exacto C++ y DEFLATE inverso)',
            variable=self.advanced_mode,
        )
        self.adv_check.pack(side='left')
        self.controls.append(self.adv_check)
        b = ttk.Button(opt, text='Opciones y dependencias', command=self.options)
        b.pack(side='right')
        self.controls.append(b)

        actions = ttk.Frame(body)
        actions.pack(fill='x', pady=(3, 6))
        self.start = ttk.Button(actions, text='▶ RECUPERAR ARCHIVOS', style='Primary.TButton', command=self.begin)
        self.start.pack(side='left', fill='x', expand=True)
        self.cancel = ttk.Button(actions, text='Cancelar', command=self.request_cancel, state='disabled')
        self.cancel.pack(side='left', padx=6)
        self.open = ttk.Button(actions, text='Abrir resultados', command=self.open_results, state='disabled')
        self.open.pack(side='right')

        self.progress = ttk.Progressbar(body, mode='determinate')
        self.progress.pack(fill='x', pady=(0, 4))
        ttk.Label(body, textvariable=self.status, wraplength=960).pack(anchor='w')

        # Main split area: results table (left) + recovered image preview (right)
        pane = ttk.PanedWindow(body, orient='horizontal')
        pane.pack(fill='both', expand=True, pady=(6, 0))

        area = ttk.Frame(pane)
        self.tree = ttk.Treeview(area, columns=('file', 'state', 'detail'), show='headings', selectmode='extended', height=4)
        for n, label, w in [('file', 'Archivo', 250), ('state', 'Estado / Categoría', 175), ('detail', 'Salida / Detalle', 240)]:
            self.tree.heading(n, text=label)
            self.tree.column(n, width=w, stretch=n != 'state')
        scroll = ttk.Scrollbar(area, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side='left', fill='both', expand=True)
        scroll.pack(side='right', fill='y')
        self.tree.bind('<<TreeviewSelect>>', self._on_select_row)
        pane.add(area, weight=3)

        self.preview_frame = ttk.Frame(pane, padding=(10, 4))
        self.preview_badge_lbl = tk.Label(
            self.preview_frame,
            textvariable=self.preview_badge,
            font=('Segoe UI', 10, 'bold'),
            fg=INK,
            bg=BG,
            anchor='w',
        )
        self.preview_badge_lbl.pack(fill='x')
        self.preview_canvas = tk.Label(
            self.preview_frame,
            text='Sin vista previa',
            bg='#e1e9f3',
            fg=MUTED_FG,
            relief='solid',
            bd=1,
            width=30,
            height=10,
        )
        self.preview_canvas.pack(fill='both', expand=True, pady=(4, 4))
        ttk.Label(self.preview_frame, textvariable=self.preview_info, wraplength=260, justify='left').pack(fill='x')
        pane.add(self.preview_frame, weight=1)

        self.protocol('WM_DELETE_WINDOW', self.close)
        self.after(80, self.poll)

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        self.row_results.clear()
        self._clear_preview()
        for i, p in enumerate(self.files):
            self.tree.insert('', 'end', iid=str(i), values=(p.name, 'Pendiente', str(p.parent)))
        self.num.set(f'{len(self.files)} archivos')

    def _clear_preview(self):
        self._preview_photo = None
        self.preview_badge.set('Vista previa')
        self.preview_badge_lbl.configure(fg=INK)
        self.preview_canvas.configure(image='', text='Sin vista previa')
        self.preview_info.set('Selecciona una imagen recuperada en la lista para previsualizarla.')

    def _show_preview_for_result(self, r):
        if not r:
            self._clear_preview()
            return
        estado = r.get('estado', '')
        out_path = None
        if r.get('ruta_salida'):
            out_path = Path(r['ruta_salida'])
        elif self.last and r.get('salida'):
            out_path = Path(self.last) / r['salida']
        if not out_path or not out_path.is_file() or out_path.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
            self._preview_photo = None
            self.preview_canvas.configure(image='', text='Sin imagen previsualizable')
            if estado == 'CANDIDATO_EXPERIMENTAL':
                self.preview_badge.set('CANDIDATO EXPERIMENTAL NO VALIDADO')
                self.preview_badge_lbl.configure(fg=WARN_FG)
            else:
                self.preview_badge.set(estado or 'Detalle')
                self.preview_badge_lbl.configure(fg=MUTED_FG)
            self.preview_info.set(r.get('nota') or r.get('motivo') or 'Sin salida de imagen.')
            return
        try:
            with Image.open(out_path, formats=['PNG', 'JPEG']) as im:
                im.load()
                orig_size = im.size
                thumb = im.convert('RGBA')
                thumb.thumbnail((260, 220))
                buf = io.BytesIO()
                thumb.save(buf, 'PNG')
            b64 = base64.b64encode(buf.getvalue()).decode('ascii')
            self._preview_photo = tk.PhotoImage(data=b64)
            self.preview_canvas.configure(image=self._preview_photo, text='')
            if estado == 'CANDIDATO_EXPERIMENTAL':
                self.preview_badge.set('CANDIDATO EXPERIMENTAL NO VALIDADO')
                self.preview_badge_lbl.configure(fg=WARN_FG)
            elif estado == 'RESPALDO_COINCIDENTE':
                self.preview_badge.set('Respaldo coincidente')
                self.preview_badge_lbl.configure(fg=OK_FG)
            else:
                self.preview_badge.set('Recuperación parcial validada')
                self.preview_badge_lbl.configure(fg=OK_FG)
            extra = r.get('perfil', '')
            if r.get('pixeles_verificables'):
                extra += f' · {r["pixeles_verificables"]} px exactos'
            elif r.get('coeficientes_preservados'):
                mcus = r['coeficientes_preservados'].get('mcus_preservados', '')
                extra += f' · {mcus} MCUs originales'
            self.preview_info.set(f'{out_path.name} ({orig_size[0]}x{orig_size[1]})\n{extra}\n{r.get("nota", "")}'.strip())
        except Exception as exc:
            self._preview_photo = None
            self.preview_canvas.configure(image='', text='No se pudo abrir vista previa')
            self.preview_info.set(str(exc))

    def _on_select_row(self, _event=None):
        sel = self.tree.selection()
        if not sel:
            return
        r = self.row_results.get(sel[0])
        if r:
            self._show_preview_for_result(r)

    def append(self, items):
        self.files = list(dict.fromkeys(self.files + [Path(p).resolve() for p in items if suitable(Path(p))]))
        self.refresh()

    def add_files(self):
        self.append(filedialog.askopenfilenames(title='Seleccionar copias GESD', filetypes=[('Archivos GESD', '*.gesd'), ('Todos', '*')]))

    def add_folder(self):
        d = filedialog.askdirectory(title='Carpeta con copias GESD')
        if d:
            self.source_roots.add(Path(d).resolve())
            self.append(collect(d))

    def remove(self):
        ii = {int(i) for i in self.tree.selection()}
        self.files = [p for i, p in enumerate(self.files) if i not in ii]
        self.refresh()

    def clear(self):
        self.files = []
        self.source_roots.clear()
        self.refresh()

    def choose_dest(self):
        d = filedialog.askdirectory(title='Carpeta de resultados')
        if d:
            self.dest.set(d)

    def options(self):
        w = tk.Toplevel(self)
        w.title('Opciones y dependencias')
        w.geometry('860x640')
        w.transient(self)
        w.grab_set()
        f = ttk.Frame(w, padding=16)
        f.pack(fill='both', expand=True)
        rows = [
            ('Ancho PNG supuesto', self.width, ''),
            ('Canales PNG (3 o 4)', self.channels, ''),
            ('Calidad JPEG (0=automática, 1–100 manual)', self.quality, ''),
            ('FFmpeg (ejecutable — requerido para M4A/MP4)', self.ffmpeg, 'file'),
            ('FAAD2 (DLL — opcional para MP4 con audio AAC)', self.faad, 'file'),
            ('untrunc (ejecutable externo — opcional para MP4)', self.untrunc, 'file'),
            ('Límite de tamaño por archivo (MiB, 1–1024)', self.max_mib, ''),
            ('Límite de tiempo en búsqueda avanzada (s, 1–600)', self.max_advanced_seconds, ''),
            ('Carpeta de JPG/PNG/MP4 sanos de referencia (opcional)', self.reference_dir, 'dir'),
            ('Buscar copias sanas en respaldos/ZIP (opcional)', self.backup_dir, 'dir'),
            ('Reanudar lote previo (carpeta Olimpo_Recovery_*)', self.resume_dir, 'dir'),
        ]
        for i, (label, var, kind) in enumerate(rows):
            ttk.Label(f, text=label).grid(row=i, column=0, sticky='w', pady=4)
            ttk.Entry(f, textvariable=var, width=34).grid(row=i, column=1, sticky='ew', padx=6)
            if kind:
                def choose(v=var, k=kind):
                    p = filedialog.askdirectory(parent=w) if k == 'dir' else filedialog.askopenfilename(parent=w)
                    if p:
                        v.set(p)
                ttk.Button(f, text='…', command=choose).grid(row=i, column=2)
        f.columnconfigure(1, weight=1)
        r_idx = len(rows)
        ttk.Checkbutton(
            f,
            text='Activar recuperación avanzada experimental (Fase 3/4) cuando fallen los métodos convencionales',
            variable=self.advanced_mode,
        ).grid(row=r_idx, column=0, columnspan=3, sticky='w', pady=(8, 2))
        ttk.Checkbutton(
            f,
            text='Guardar candidatos experimentales NO validados por separado (subcarpeta candidatos_experimentales/)',
            variable=self.save_experimental,
        ).grid(row=r_idx + 1, column=0, columnspan=3, sticky='w', pady=(2, 6))
        caps = native_capabilities()
        native_txt = (
            f"Bibliotecas C++ nativas incluidas: ExactEOI={'ACTIVA' if caps['exact_eoi_native'] else 'NO DISPONIBLE'} · "
            f"ReverseDeflateV4={'ACTIVA (C++)' if caps['deflate_v4_native'] else 'Python (paridad exacta)'}."
        )
        ttk.Label(
            f,
            text=(
                f'{native_txt}\n'
                'Fotografías (PNG y JPG/JPEG): listas desde el primer inicio, sin instalar Python ni configurar bibliotecas.\n'
                'Audio y video (M4A/MP4): requieren FFmpeg externo (en PATH o seleccionado arriba); FAAD2 y untrunc son opcionales para MP4.\n'
                'Solo se utilizan datos originales intactos localmente; nunca se transmiten archivos ni se modifican originales.'
            ),
            wraplength=780,
        ).grid(row=r_idx + 2, column=0, columnspan=3, sticky='w', pady=8)
        ttk.Button(f, text='Aceptar', command=w.destroy).grid(row=r_idx + 3, column=2)

    def build_settings(self):
        return Settings(
            width=int(self.width.get()),
            channels=int(self.channels.get()),
            jpeg_quality=int(self.quality.get()),
            ffmpeg=self.ffmpeg.get().strip(),
            faad=self.faad.get().strip(),
            untrunc=self.untrunc.get().strip(),
            max_mib=int(self.max_mib.get()),
            reference_dir=self.reference_dir.get().strip(),
            backup_dir=self.backup_dir.get().strip(),
            advanced_mode=bool(self.advanced_mode.get()),
            save_experimental_candidates=bool(self.save_experimental.get()),
            max_advanced_seconds=float(self.max_advanced_seconds.get()),
        )

    def request_cancel(self):
        self.stop.set()
        self.cancel.configure(state='disabled')
        self.status.set('Cancelando proceso… deteniendo búsqueda avanzada en curso.')

    def begin(self):
        if self.busy:
            return
        try:
            resume = self.resume_dir.get().strip() or None
            if not self.files:
                raise ValueError('Selecciona al menos un archivo .gesd.')
            if not resume and (not self.dest.get().strip() or not Path(self.dest.get()).is_dir()):
                raise ValueError('Selecciona una carpeta de destino válida.')
            if resume and not Path(resume).is_dir():
                raise ValueError('La carpeta de lote a reanudar no existe.')
            s = self.build_settings()
            if s.backup_dir and not Path(s.backup_dir).is_dir():
                raise ValueError('Carpeta de respaldos inexistente.')
            if s.reference_dir and not Path(s.reference_dir).is_dir():
                raise ValueError('Carpeta de referencia inexistente.')
            if (
                not 1 <= s.width <= 10000
                or s.channels not in (3, 4)
                or not 0 <= s.jpeg_quality <= 100
                or not 1 <= s.max_mib <= 1024
                or not 1.0 <= s.max_advanced_seconds <= 600.0
            ):
                raise ValueError('Opciones inválidas.')
        except ValueError as e:
            messagebox.showerror('Revisa los datos', str(e))
            return
        self.stop.clear()
        self.busy = True
        self.refresh()
        self.start.configure(state='disabled')
        self.cancel.configure(state='normal')
        self.open.configure(state='disabled')
        for b in self.controls:
            b.configure(state='disabled')
        self.progress.configure(maximum=len(self.files), value=0)
        files = list(self.files)
        dest = self.dest.get()

        def worker():
            try:
                self.events.put((
                    'done',
                    run(
                        files,
                        dest,
                        s,
                        lambda *a: self.events.put(('step', a)),
                        self.stop.is_set,
                        resume_dir=resume,
                        source_roots=tuple(self.source_roots),
                        detail_cb=lambda *a: self.events.put(('detail', a)),
                    ),
                ))
            except Exception as e:
                self.events.put(('error', str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == 'detail':
                    idx, total, name, stage_msg = payload
                    self.status.set(f'{idx + 1}/{total}  ·  {name}  ·  {stage_msg}')
                    iid = str(idx)
                    if self.tree.exists(iid):
                        self.tree.item(iid, values=(name, 'Analizando…', stage_msg))
                elif kind == 'step':
                    i, total, name, r = payload
                    self.progress.configure(value=i)
                    self.status.set(f'{i}/{total}  ·  {name}')
                    if r:
                        state_label = {
                            'RECUPERACION_PARCIAL': 'Parcial validada',
                            'RECUPERACION_PARCIAL_SOLO_AUDIO': 'Solo audio (parcial)',
                            'RESPALDO_COINCIDENTE': 'Respaldo coincidente',
                            'CANDIDATO_EXPERIMENTAL': 'Candidato experimental',
                            'CLAVE_REQUERIDA': 'Clave requerida',
                        }.get(r['estado'], 'No recuperado')
                        iid = str(i - 1)
                        self.row_results[iid] = r
                        detail_txt = r.get('salida') or r.get('motivo_especifico') or r.get('motivo', '')
                        self.tree.item(iid, values=(name, state_label, detail_txt))
                        if r.get('estado') in ('RECUPERACION_PARCIAL', 'RESPALDO_COINCIDENTE', 'CANDIDATO_EXPERIMENTAL'):
                            self._show_preview_for_result(r)
                    else:
                        self.tree.item(str(i), values=(name, 'Analizando…', 'Iniciando…'))
                else:
                    self.busy = False
                    self.start.configure(state='normal')
                    self.cancel.configure(state='disabled')
                    for b in self.controls:
                        b.configure(state='normal')
                    if kind == 'done':
                        self.last, rows = payload
                        ok = sum(r['estado'] in ('RECUPERACION_PARCIAL', 'RECUPERACION_PARCIAL_SOLO_AUDIO') for r in rows)
                        cands = sum(r['estado'] == 'CANDIDATO_EXPERIMENTAL' for r in rows)
                        copias = sum(r['estado'] == 'RESPALDO_COINCIDENTE' for r in rows)
                        self.status.set(
                            f'{ok}/{len(rows)} parciales validadas · {cands} candidatos experimentales · '
                            f'{copias} respaldos. Informes CSV/JSON en: {self.last}'
                        )
                        self.open.configure(state='normal')
                    else:
                        messagebox.showerror('Error', payload)
                        self.status.set(payload)
        except queue.Empty:
            pass
        self.after(80, self.poll)

    def open_results(self):
        if self.last and os.name == 'nt':
            os.startfile(str(self.last))
        elif self.last:
            messagebox.showinfo('Resultados', str(self.last))

    def close(self):
        if self.busy:
            messagebox.showinfo('Proceso activo', 'Cancela el proceso y espera a que termine el archivo actual.')
            return
        self.destroy()


def _run_self_test():
    import importlib.util
    import json
    from tempfile import TemporaryDirectory
    import numpy as np
    import png_recovery as pr

    if getattr(sys, 'frozen', False):
        for module in ('PIL.ImageMath', 'PIL._imagingmath'):
            assert importlib.util.find_spec(module) is None, f'Unexpected vulnerable component: {module}'
        caps = native_capabilities()
        assert caps['exact_eoi_native'], f'Expected bundled native exact_eoi_dp DLL, got {caps}'
        assert caps['deflate_v4_native'], f'Expected bundled native deflate_reverse_v4 DLL, got {caps}'

    for fmt in ('JPEG', 'PNG'):
        image = io.BytesIO()
        Image.new('RGB', (32, 32), (66, 99, 120)).save(image, fmt)
        image.seek(0)
        with Image.open(image, formats=[fmt]) as decoded:
            decoded.load()
            assert decoded.size == (32, 32) and decoded.format == fmt

    root = App()
    root.update()
    assert root.tree['columns'] == ('file', 'state', 'detail')
    assert 'RECUPERAR ARCHIVOS' in str(root.start.cget('text'))
    assert root.advanced_mode.get() is True
    assert root.winfo_exists()
    for width, height in [(1040, 680), (900, 500), (1366, 690)]:
        root.geometry(f'{width}x{height}')
        root.update_idletasks()
        root.update()
        assert root.start.winfo_ismapped(), f'Recovery button hidden at {width}x{height}'
        assert root.start.winfo_height() > 10
        assert root.start.winfo_rooty() + root.start.winfo_height() <= root.winfo_rooty() + root.winfo_height(), 'Recovery button clipped'
        assert root.start.winfo_rootx() >= root.winfo_rootx()
        assert root.tree.winfo_rooty() >= root.start.winfo_rooty() + root.start.winfo_height(), 'Tree overlaps action'

    # End-to-end frozen/source GUI smoke test: synthetic GESD -> run() -> CSV/JSON + preview load
    with TemporaryDirectory() as td:
        tdp = Path(td)
        src = tdp / 'in'
        dst = tdp / 'out'
        src.mkdir()
        dst.mkdir()
        from experimental.phase3.jpeg_phase3_research import _generate_diverse_scene
        rng = np.random.default_rng(77)
        base_arr = _generate_diverse_scene(1280, 960, seed=77).astype(np.int16)
        arr = np.clip(base_arr + rng.integers(-22, 23, base_arr.shape), 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=95, subsampling=2, optimize=False)
        raw_jpg = buf.getvalue()
        assert len(raw_jpg) > pr.KNOWN_PREFIX + 8192, f'Smoke JPEG too small: {len(raw_jpg)}'
        gesd = raw_jpg[:5] + bytes(pr.KNOWN_PREFIX - 5) + raw_jpg[pr.KNOWN_PREFIX:] + bytes(pr.FOOTER - len(pr.MARKER)) + pr.MARKER
        in_file = src / 'sample_smoke.jpg.gesd'
        in_file.write_bytes(gesd)
        root.append([in_file])
        root.dest.set(str(dst))
        s = root.build_settings()
        run_dir, rows = run([in_file], dst, s)
        assert len(rows) == 1 and rows[0]['estado'] == 'RECUPERACION_PARCIAL', rows
        assert (run_dir / 'resultados.csv').is_file()
        assert (run_dir / 'resultados.json').is_file()
        rep = json.loads((run_dir / 'resultados.json').read_text(encoding='utf-8'))
        assert rep['resumen']['parciales_validadas'] == 1
        root.last = run_dir
        root._show_preview_for_result(rows[0])
        assert root._preview_photo is not None
    root.destroy()


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        _run_self_test()
    else:
        App().mainloop()
