// Today's fire dots (thousands of them) on one canvas that stays the same size while the map zooms.
// Leaflet's own canvas layer is stretched during a zoom and redrawn at the end, so the dots grew and then snapped
// back. This one isn't stretched: while Leaflet animates a zoom, it redraws the dots every frame at the spot the
// zoom has reached, read from a hidden marker that Leaflet animates like any other layer.
import L from 'leaflet'

const R = 3.5, FILL = 'rgba(232, 69, 44, .9)', EDGE = '#FFFFFF', EDGE_W = 0.8   // as the old CircleMarkers

export const DotLayer = L.Layer.extend({
  initialize(points) { this._ll = points },                       // [[lat, lon], …]

  onAdd(map) {
    this._canvas = L.DomUtil.create('canvas', 'dot-layer')
    this._canvas.style.pointerEvents = 'none'
    this._ghost = L.DomUtil.create('div', 'leaflet-zoom-animated')   // moved by Leaflet's zoom transition; never visible
    this._ghost.style.cssText = 'position:absolute;width:0;height:0;visibility:hidden'
    const pane = this.getPane()
    pane.appendChild(this._canvas); pane.appendChild(this._ghost)
    this._reset()
  },
  onRemove() { cancelAnimationFrame(this._raf); this._canvas.remove(); this._ghost.remove() },
  getEvents() { return { viewreset: this._reset, zoom: this._reset, move: this._reset, moveend: this._reset, resize: this._reset, zoomanim: this._onAnim, zoomend: this._endAnim } },

  setPoints(points) { this._ll = points; if (this._map) this._reset() },

  _reset() {                                                      // canvas over the whole view, dots at their place for this zoom
    if (this._anim) return
    const map = this._map, size = map.getSize(), dpr = window.devicePixelRatio || 1
    this._min = map.containerPointToLayerPoint([0, 0])
    this._zoom = map.getZoom(); this._center = map.getCenter()
    L.DomUtil.setPosition(this._canvas, this._min)
    L.DomUtil.setTransform(this._ghost, this._min, 1)
    const c = this._canvas
    if (c.width !== size.x * dpr || c.height !== size.y * dpr) { c.width = size.x * dpr; c.height = size.y * dpr; c.style.width = `${size.x}px`; c.style.height = `${size.y}px` }
    this._pts = this._ll.map((p) => map.latLngToLayerPoint(p).subtract(this._min))   // canvas pixels at this zoom
    this._draw(1, 0, 0)
  },

  _onAnim(e) {                                                    // Leaflet is about to animate to e.zoom: send the ghost where the view will be
    const map = this._map, scale = map.getZoomScale(e.zoom, this._zoom)
    const half = map.getSize().multiplyBy(0.5)
    const off = half.multiplyBy(-scale).add(map.project(this._center, e.zoom)).subtract(map._getNewPixelOrigin(e.center, e.zoom))   // where today's view's top-left lands (Leaflet's own renderer formula)
    this._anim = true
    L.DomUtil.setTransform(this._ghost, off, scale)
    const frame = () => {                                         // follow the ghost's transition frame by frame
      const m = new DOMMatrixReadOnly(getComputedStyle(this._ghost).transform)
      this._draw(m.a, m.e - this._min.x, m.f - this._min.y)
      if (this._anim) this._raf = requestAnimationFrame(frame)
    }
    cancelAnimationFrame(this._raf); this._raf = requestAnimationFrame(frame)
  },
  _endAnim() { this._anim = false; cancelAnimationFrame(this._raf); this._reset() },

  _draw(k, dx, dy) {                                              // each dot at (its spot × k + offset), always R pixels
    const c = this._canvas, g = c.getContext('2d'), dpr = window.devicePixelRatio || 1, w = c.width / dpr, h = c.height / dpr
    g.setTransform(dpr, 0, 0, dpr, 0, 0)
    g.clearRect(0, 0, w, h)
    g.beginPath()
    for (const p of this._pts) {
      const x = p.x * k + dx, y = p.y * k + dy
      if (x < -R || y < -R || x > w + R || y > h + R) continue
      g.moveTo(x + R, y); g.arc(x, y, R, 0, Math.PI * 2)
    }
    g.fillStyle = FILL; g.fill()
    g.lineWidth = EDGE_W; g.strokeStyle = EDGE; g.stroke()
  },
})
