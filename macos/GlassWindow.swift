import Cocoa
import WebKit

/// A borderless-looking window whose visible edge is the ceramic casing drawn
/// by the page (`.casing` in waypost/ui/static/css/base.css).
///
/// The corner radius and the top bar height repeat the values of that file.
final class GlassWindow: NSWindow, WKScriptMessageHandler {
    static let messageName = "waypostWindow"
    private static let cornerRadius: CGFloat = 26
    private static let barCentre: CGFloat = 37
    private static let firstLight: CGFloat = 24
    private static let lightStep: CGFloat = 20

    private let glass = NSView()
    private weak var page: WKWebView?
    private var observers: [NSObjectProtocol] = []
    private var mouseMonitor: Any?
    private var lastMouseDown: NSEvent?

    init(page: WKWebView, size: NSSize) {
        self.page = page
        super.init(
            contentRect: NSRect(origin: .zero, size: size),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        appearance = NSAppearance(named: .darkAqua)
        titlebarAppearsTransparent = true
        titleVisibility = .hidden
        isReleasedWhenClosed = false
        isOpaque = false
        backgroundColor = .clear
        // A menu-bar (accessory) app does not get full screen windows by default.
        collectionBehavior.insert(.fullScreenPrimary)
        installGlass(around: page)
        observeWindow()
    }

    deinit {
        observers.forEach(NotificationCenter.default.removeObserver)
        if let mouseMonitor { NSEvent.removeMonitor(mouseMonitor) }
    }

    /// The layer stays black while a page loads, so the desktop never flashes through.
    private func installGlass(around page: WKWebView) {
        glass.wantsLayer = true
        glass.layer?.backgroundColor = NSColor.black.cgColor
        glass.layer?.cornerRadius = Self.cornerRadius
        glass.layer?.masksToBounds = true
        contentView = glass
        page.setValue(false, forKey: "drawsBackground")
        page.frame = glass.bounds
        page.autoresizingMask = [.width, .height]
        glass.addSubview(page)
        page.configuration.userContentController.add(WeakHandler(self), name: Self.messageName)
    }

    private func observeWindow() {
        let center = NotificationCenter.default
        let moments: [NSNotification.Name] = [
            NSWindow.didResizeNotification, NSWindow.didBecomeKeyNotification, NSWindow.didResignKeyNotification,
            NSWindow.didEndLiveResizeNotification,
        ]
        observers = moments.map { name in
            center.addObserver(forName: name, object: self, queue: nil) { [weak self] _ in self?.placeLights() }
        }
        observers.append(center.addObserver(forName: NSWindow.willEnterFullScreenNotification, object: self, queue: nil) {
            [weak self] _ in self?.setFullScreenLook(true)
        })
        observers.append(center.addObserver(forName: NSWindow.didExitFullScreenNotification, object: self, queue: nil) {
            [weak self] _ in self?.setFullScreenLook(false)
        })
        // performDrag needs the real event; the page's message arrives after it.
        mouseMonitor = NSEvent.addLocalMonitorForEvents(matching: .leftMouseDown) { [weak self] event in
            if event.window === self { self?.lastMouseDown = event }
            return event
        }
    }

    private var isFullScreen: Bool { styleMask.contains(.fullScreen) }

    /// Centres the traffic lights on the page's top bar.
    ///
    /// The system title bar is only 32 pt high, and AppKit delivers no clicks to a
    /// button outside its superview, so the title bar grows to the bar's height first.
    func placeLights() {
        guard !isFullScreen,
              let titleBar = standardWindowButton(.closeButton)?.superview,
              let container = titleBar.superview, let frameView = container.superview else { return }
        let height = Self.barCentre * 2
        container.frame = NSRect(x: 0, y: frameView.bounds.height - height, width: frameView.bounds.width, height: height)
        titleBar.frame = container.bounds
        let kinds: [NSWindow.ButtonType] = [.closeButton, .miniaturizeButton, .zoomButton]
        for (index, kind) in kinds.enumerated() {
            guard let button = standardWindowButton(kind) else { continue }
            button.setFrameOrigin(NSPoint(
                x: Self.firstLight + CGFloat(index) * Self.lightStep,
                y: (height - button.frame.height) / 2
            ))
        }
    }

    private func setFullScreenLook(_ on: Bool) {
        glass.layer?.cornerRadius = on ? 0 : Self.cornerRadius
        syncPage(fullScreen: on)
        if !on { placeLights() }
    }

    /// Called after every navigation too: a new page does not know the window's state.
    func syncPage() {
        syncPage(fullScreen: isFullScreen)
        placeLights()
        invalidateShadow()
    }

    private func syncPage(fullScreen: Bool) {
        page?.evaluateJavaScript("document.documentElement.classList.toggle('fullscreen', \(fullScreen))")
    }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        switch message.body as? String {
        case "drag":
            // The button may be up again by the time the message arrives.
            guard NSEvent.pressedMouseButtons & 1 == 1, let event = lastMouseDown, !isFullScreen else { return }
            performDrag(with: event)
        case "zoom":
            performTitleBarDoubleClick()
        default:
            break
        }
    }

    /// Follows the system setting for a double click on a title bar.
    private func performTitleBarDoubleClick() {
        switch UserDefaults.standard.string(forKey: "AppleActionOnDoubleClick") {
        case "Minimize": performMiniaturize(nil)
        case "None": break
        default: performZoom(nil)
        }
    }
}

/// WKUserContentController retains its handlers; this breaks the cycle with the window.
private final class WeakHandler: NSObject, WKScriptMessageHandler {
    private weak var target: WKScriptMessageHandler?
    init(_ target: WKScriptMessageHandler) { self.target = target }
    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        target?.userContentController(controller, didReceive: message)
    }
}
