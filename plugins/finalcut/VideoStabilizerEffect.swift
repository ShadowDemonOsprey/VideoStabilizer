//
//  VideoStabilizerEffect.swift
//  Video Stabilizer - Final Cut Pro Effect Plugin
//
//  Created by VideoStabilizer Team.
//  Copyright © 2024 VideoStabilizer. All rights reserved.
//

import Foundation
import FxPlug
import CoreImage
import CoreVideo
import os.log

@objc(VideoStabilizerEffect)
class VideoStabilizerEffect: NSObject, FxCustomFilterProtocol {
    
    // MARK: - Properties
    
    private var filterDescription: FxFilterDescription?
    private var parameterSet: FxParameterSet?
    private var apiEndpoint: String = "https://api.videostabilizer.ai"
    private var apiKey: String = ""
    private var algorithm: String = "hybrid"
    private var strength: Float = 0.8
    private var rollingShutterCorrection: Bool = true
    
    // Frame processing
    private var frameBuffer: [CVPixelBuffer] = []
    private let maxBufferSize = 30
    private var frameCount: Int = 0
    private let processingQueue = DispatchQueue(label: "com.videostabilizer.processing", qos: .userInitiated)
    
    // Job management
    private var currentJobId: String?
    private var isProcessing = false
    private let logger = OSLog(subsystem: "ai.videostabilizer.finalcut", category: "effect")
    
    // MARK: - FxCustomFilterProtocol
    
    override init() {
        super.init()
        loadSettings()
    }
    
    // Required: Return filter description
    func filterDescription() -> FxFilterDescription {
        if filterDescription == nil {
            filterDescription = FxFilterDescription()
            filterDescription?.name = "Video Stabilizer"
            filterDescription?.category = "AI Enhancement"
            filterDescription?.effectType = .video
            filterDescription?.supportsFloatProcessing = true
            filterDescription?.supports16BitProcessing = true
            filterDescription?.supports32BitProcessing = true
        }
        return filterDescription!
    }
    
    // Required: Create parameter set
    func createParameterSet() -> FxParameterSet {
        let paramSet = FxParameterSet()
        
        // Algorithm selection
        let algorithmParam = FxParameter()
        algorithmParam.name = "Algorithm"
        algorithmParam.type = .popup
        algorithmParam.popupValues = [
            "Hybrid (Recommended)",
            "Traditional (Fast)",
            "RAFT Optical Flow",
            "StableNet (Deep Learning)",
            "DIFRINT (Best Quality)"
        ]
        algorithmParam.defaultValue = 0
        algorithmParam.valueChangedBlock = { [weak self] value in
            self?.algorithm = ["hybrid", "traditional", "raft", "stable_net", "difrint"][Int(value)]
            self?.saveSettings()
        }
        paramSet.addParameter(algorithmParam)
        
        // Strength slider
        let strengthParam = FxParameter()
        strengthParam.name = "Strength"
        strengthParam.type = .float
        strengthParam.minValue = 0.0
        strengthParam.maxValue = 1.0
        strengthParam.defaultValue = 0.8
        strengthParam.valueChangedBlock = { [weak self] value in
            self?.strength = Float(value)
            self?.saveSettings()
        }
        paramSet.addParameter(strengthParam)
        
        // Rolling shutter correction
        let rsParam = FxParameter()
        rsParam.name = "Rolling Shutter Correction"
        rsParam.type = .boolean
        rsParam.defaultValue = 1.0
        rsParam.valueChangedBlock = { [weak self] value in
            self?.rollingShutterCorrection = value > 0.5
            self?.saveSettings()
        }
        paramSet.addParameter(rsParam)
        
        // API Settings (advanced)
        let apiEndpointParam = FxParameter()
        apiEndpointParam.name = "API Endpoint"
        apiEndpointParam.type = .string
        apiEndpointParam.defaultValue = "https://api.videostabilizer.ai"
        apiEndpointParam.valueChangedBlock = { [weak self] value in
            self?.apiEndpoint = value as? String ?? ""
            self?.saveSettings()
        }
        paramSet.addParameter(apiEndpointParam)
        
        let apiKeyParam = FxParameter()
        apiKeyParam.name = "API Key"
        apiKeyParam.type = .string
        apiKeyParam.defaultValue = ""
        apiKeyParam.isSecure = true
        apiKeyParam.valueChangedBlock = { [weak self] value in
            self?.apiKey = value as? String ?? ""
            self?.saveSettings()
        }
        paramSet.addParameter(apiKeyParam)
        
        // Process button
        let processParam = FxParameter()
        processParam.name = "Process"
        processParam.type = .button
        processParam.buttonAction = { [weak self] in
            self?.processCurrentClip()
        }
        paramSet.addParameter(processParam)
        
        // Progress indicator
        let progressParam = FxParameter()
        progressParam.name = "Progress"
        progressParam.type = .float
        progressParam.minValue = 0.0
        progressParam.maxValue = 100.0
        progressParam.defaultValue = 0.0
        progressParam.isReadOnly = true
        paramSet.addParameter(progressParam)
        
        // Status text
        let statusParam = FxParameter()
        statusParam.name = "Status"
        statusParam.type = .string
        statusParam.defaultValue = "Ready"
        statusParam.isReadOnly = true
        paramSet.addParameter(statusParam)
        
        self.parameterSet = paramSet
        return paramSet
    }
    
    // Required: Render effect
    func render(
        _ inputImage: CIImage,
        at time: CMTime,
        with parameters: FxParameterSet,
        output: inout CIImage
    ) -> Bool {
        // For real-time preview, we use local processing
        // Full quality processing happens via API
        
        if isProcessing {
            // Return last processed frame or original
            output = inputImage
            return true
        }
        
        // Add frame to buffer for motion analysis
        if let pixelBuffer = inputImage.cgImage?.pixelBuffer {
            addFrameToBuffer(pixelBuffer)
        }
        
        // Apply lightweight local stabilization for preview
        output = applyLocalStabilization(inputImage)
        return true
    }
    
    // Required: Get render quality
    func renderQuality() -> FxRenderQuality {
        return .high
    }
    
    // Optional: Custom UI
    func customUI() -> NSViewController? {
        return VideoStabilizerViewController(effect: self)
    }
    
    // MARK: - Settings
    
    private func loadSettings() {
        let defaults = UserDefaults.standard
        apiEndpoint = defaults.string(forKey: "api_endpoint") ?? "https://api.videostabilizer.ai"
        apiKey = defaults.string(forKey: "api_key") ?? ""
        algorithm = defaults.string(forKey: "default_algorithm") ?? "hybrid"
        strength = defaults.float(forKey: "default_strength") ?? 0.8
    }
    
    private func saveSettings() {
        let defaults = UserDefaults.standard
        defaults.set(apiEndpoint, forKey: "api_endpoint")
        defaults.set(apiKey, forKey: "api_key")
        defaults.set(algorithm, forKey: "default_algorithm")
        defaults.set(strength, forKey: "default_strength")
    }
    
    // MARK: - Frame Processing
    
    private func addFrameToBuffer(_ pixelBuffer: CVPixelBuffer) {
        frameBuffer.append(pixelBuffer)
        if frameBuffer.count > maxBufferSize {
            frameBuffer.removeFirst()
        }
        frameCount += 1
    }
    
    private func applyLocalStabilization(_ image: CIImage) -> CIImage {
        // Lightweight optical flow stabilization for preview
        // In production, this would use Core Image's CIPerspectiveTransform
        // or a custom Metal kernel
        
        guard frameBuffer.count >= 2 else { return image }
        
        // Simple motion estimation using phase correlation
        // This is a placeholder - real implementation would use
        // VNTranslationalImageRegistrationRequest or custom Metal
        
        return image
    }
    
    // MARK: - API Processing
    
    private func processCurrentClip() {
        guard !isProcessing else { return }
        
        isProcessing = true
        updateStatus("Uploading...")
        updateProgress(0)
        
        // Get current clip from timeline
        // This would use FxPlug's timeline access APIs
        guard let clipURL = getCurrentClipURL() else {
            updateStatus("Error: No clip selected")
            isProcessing = false
            return
        }
        
        processingQueue.async { [weak self] in
            self?.submitStabilizationJob(clipURL: clipURL)
        }
    }
    
    private func getCurrentClipURL() -> URL? {
        // Access current clip from Final Cut Pro timeline
        // This requires FxPlug host integration
        return nil
    }
    
    private func submitStabilizationJob(clipURL: URL) {
        // Upload clip to API
        var request = URLRequest(url: URL(string: "\(apiEndpoint)/api/v1/jobs")!)
        request.httpMethod = "POST"
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        
        let boundary = UUID().uuidString
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        
        var body = Data()
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"algorithm\"\r\n\r\n".data(using: .utf8)!)
        body.append("\(algorithm)\r\n".data(using: .utf8)!)
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"strength\"\r\n\r\n".data(using: .utf8)!)
        body.append("\(strength)\r\n".data(using: .utf8)!)
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"output_format\"\r\n\r\n".data(using: .utf8)!)
        body.append("mov\r\n".data(using: .utf8)!)
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"output_codec\"\r\n\r\n".data(using: .utf8)!)
        body.append("prores\r\n".data(using: .utf8)!)
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"rolling_shutter_correction\"\r\n\r\n".data(using: .utf8)!)
        body.append("\(rollingShutterCorrection)\r\n".data(using: .utf8)!)
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"file\"; filename=\"\(clipURL.lastPathComponent)\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: video/quicktime\r\n\r\n".data(using: .utf8)!)
        
        if let fileData = try? Data(contentsOf: clipURL) {
            body.append(fileData)
        }
        body.append("\r\n--\(boundary)--\r\n".data(using: .utf8)!)
        
        request.httpBody = body
        
        let task = URLSession.shared.dataTask(with: request) { [weak self] data, response, error in
            guard let self = self else { return }
            
            if let error = error {
                DispatchQueue.main.async {
                    self.updateStatus("Error: \(error.localizedDescription)")
                    self.isProcessing = false
                }
                return
            }
            
            guard let data = data,
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let jobId = json["job_id"] as? String else {
                DispatchQueue.main.async {
                    self.updateStatus("Error: Invalid response")
                    self.isProcessing = false
                }
                return
            }
            
            self.currentJobId = jobId
            self.pollJobStatus(jobId: jobId)
        }
        
        task.resume()
    }
    
    private func pollJobStatus(jobId: String) {
        guard isProcessing else { return }
        
        var request = URLRequest(url: URL(string: "\(apiEndpoint)/api/v1/jobs/\(jobId)")!)
        request.httpMethod = "GET"
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        
        let task = URLSession.shared.dataTask(with: request) { [weak self] data, response, error in
            guard let self = self else { return }
            
            if let error = error {
                os_log("Poll error: %@", log: self.logger, type: .error, error.localizedDescription)
                self.scheduleNextPoll(jobId: jobId)
                return
            }
            
            guard let data = data,
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let status = json["status"] as? String else {
                self.scheduleNextPoll(jobId: jobId)
                return
            }
            
            let progress = json["progress_percent"] as? Double ?? 0
            
            DispatchQueue.main.async {
                self.updateProgress(Float(progress))
                self.updateStatus("\(status.capitalized): \(Int(progress))%")
            }
            
            if status == "completed" {
                self.handleJobCompleted(json)
            } else if status == "failed" {
                self.handleJobFailed(json)
            } else {
                self.scheduleNextPoll(jobId: jobId)
            }
        }
        
        task.resume()
    }
    
    private func scheduleNextPoll(jobId: String) {
        DispatchQueue.global().asyncAfter(deadline: .now() + 2) { [weak self] in
            self?.pollJobStatus(jobId: jobId)
        }
    }
    
    private func handleJobCompleted(_ json: [String: Any]) {
        isProcessing = false
        currentJobId = nil
        
        guard let outputUrl = json["output_url"] as? String else {
            updateStatus("Error: No output URL")
            return
        }
        
        // Download and replace clip
        downloadAndReplaceClip(outputUrl)
        
        updateStatus("Completed!")
        updateProgress(100)
    }
    
    private func handleJobFailed(_ json: [String: Any]) {
        isProcessing = false
        currentJobId = nil
        
        let error = json["error_message"] as? String ?? "Unknown error"
        updateStatus("Failed: \(error)")
        updateProgress(0)
    }
    
    private func downloadAndReplaceClip(_ urlString: String) {
        guard let url = URL(string: urlString) else { return }
        
        let task = URLSession.shared.downloadTask(with: url) { [weak self] localURL, response, error in
            guard let self = self,
                  let localURL = localURL,
                  error == nil else {
                self?.updateStatus("Download failed")
                return
            }
            
            // Move to final location and replace in timeline
            let destinationURL = self.getDestinationURL(for: localURL)
            
            do {
                try FileManager.default.moveItem(at: localURL, to: destinationURL)
                self.replaceClipInTimeline(with: destinationURL)
            } catch {
                self.updateStatus("Replace failed: \(error.localizedDescription)")
            }
        }
        
        task.resume()
    }
    
    private func getDestinationURL(for sourceURL: URL) -> URL {
        let tempDir = FileManager.default.temporaryDirectory
        return tempDir.appendingPathComponent("stabilized_\(UUID().uuidString).mov")
    }
    
    private func replaceClipInTimeline(with url: URL) {
        // Use FxPlug APIs to replace clip in timeline
        // This would involve the host application's timeline APIs
        os_log("Replacing clip with: %@", log: logger, type: .info, url.path)
    }
    
    // MARK: - UI Updates
    
    private func updateProgress(_ value: Float) {
        DispatchQueue.main.async { [weak self] in
            self?.parameterSet?.parameterNamed("Progress")?.value = value
        }
    }
    
    private func updateStatus(_ text: String) {
        DispatchQueue.main.async { [weak self] in
            self?.parameterSet?.parameterNamed("Status")?.value = text
        }
    }
}

// MARK: - Custom View Controller

class VideoStabilizerViewController: NSViewController {
    weak var effect: VideoStabilizerEffect?
    
    init(effect: VideoStabilizerEffect) {
        self.effect = effect
        super.init(nibName: nil, bundle: nil)
    }
    
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }
    
    override func loadView() {
        let view = NSView(frame: NSRect(x: 0, y: 0, width: 380, height: 500))
        self.view = view
        setupUI()
    }
    
    private func setupUI() {
        let stackView = NSStackView()
        stackView.orientation = .vertical
        stackView.spacing = 12
        stackView.edgeInsets = NSEdgeInsets(top: 16, left: 16, bottom: 16, right: 16)
        view.addSubview(stackView)
        
        stackView.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            stackView.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            stackView.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            stackView.topAnchor.constraint(equalTo: view.topAnchor),
            stackView.bottomAnchor.constraint(equalTo: view.bottomAnchor),
        ])
        
        // Title
        let titleLabel = NSTextField(labelWithString: "Video Stabilizer")
        titleLabel.font = .systemFont(ofSize: 18, weight: .bold)
        stackView.addArrangedSubview(titleLabel)
        
        // Algorithm
        let algoLabel = NSTextField(labelWithString: "Algorithm")
        stackView.addArrangedSubview(algoLabel)
        
        let algoPopup = NSPopUpButton()
        algoPopup.addItems(withTitles: [
            "Hybrid (Recommended)",
            "Traditional (Fast)",
            "RAFT Optical Flow",
            "StableNet (Deep Learning)",
            "DIFRINT (Best Quality)"
        ])
        algoPopup.target = self
        algoPopup.action = #selector(algorithmChanged(_:))
        stackView.addArrangedSubview(algoPopup)
        
        // Strength
        let strengthLabel = NSTextField(labelWithString: "Strength: 0.80")
        stackView.addArrangedSubview(strengthLabel)
        
        let strengthSlider = NSSlider(value: 0.8, minValue: 0, maxValue: 1, target: self, action: #selector(strengthChanged(_:)))
        strengthSlider.numberOfTickMarks = 11
        stackView.addArrangedSubview(strengthSlider)
        
        // Rolling shutter
        let rsCheckbox = NSButton(checkboxWithTitle: "Rolling Shutter Correction", target: self, action: #selector(rollingShutterChanged(_:)))
        rsCheckbox.state = .on
        stackView.addArrangedSubview(rsCheckbox)
        
        // Progress
        let progressBar = NSProgressIndicator()
        progressBar.minValue = 0
        progressBar.maxValue = 100
        progressBar.isIndeterminate = false
        stackView.addArrangedSubview(progressBar)
        
        let statusLabel = NSTextField(labelWithString: "Ready")
        statusLabel.textColor = .secondaryLabelColor
        stackView.addArrangedSubview(statusLabel)
        
        // Process button
        let processButton = NSButton(title: "Stabilize Clip", target: self, action: #selector(processClicked(_:)))
        processButton.bezelStyle = .rounded
        stackView.addArrangedSubview(processButton)
        
        // Store references
        // ... (use tags or properties)
    }
    
    @objc private func algorithmChanged(_ sender: NSPopUpButton) {
        effect?.algorithm = ["hybrid", "traditional", "raft", "stable_net", "difrint"][sender.indexOfSelectedItem]
    }
    
    @objc private func strengthChanged(_ sender: NSSlider) {
        effect?.strength = Float(sender.floatValue)
        // Update label
    }
    
    @objc private func rollingShutterChanged(_ sender: NSButton) {
        effect?.rollingShutterCorrection = sender.state == .on
    }
    
    @objc private func processClicked(_ sender: NSButton) {
        effect?.processCurrentClip()
    }
}