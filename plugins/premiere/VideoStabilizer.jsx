/*
 * Video Stabilizer - Premiere Pro Panel
 * 
 * This panel integrates with Premiere Pro to provide AI-powered
 * video stabilization directly in the editing workflow.
 */

// @ts-check
/* global app, Window, Button, Group, StaticText, DropDownList, Slider, Checkbox, ProgressBar, ScriptUI */

(function() {
    'use strict';
    
    // Configuration
    const CONFIG = {
        apiEndpoint: 'https://api.videostabilizer.ai',
        apiKey: '',
        defaultAlgorithm: 'hybrid',
        defaultStrength: 0.8,
    };
    
    // State
    let selectedClips = [];
    let isProcessing = false;
    let currentJobId = null;
    let progressInterval = null;
    
    // UI Elements
    let win = null;
    let clipList = null;
    let algorithmDropdown = null;
    let strengthSlider = null;
    let rollingShutterCheckbox = null;
    let processButton = null;
    let cancelButton = null;
    let progressBar = null;
    let statusText = null;
    let outputFormatDropdown = null;
    let advancedGroup = null;
    let settingsButton = null;
    
    // Initialize panel
    function initialize() {
        buildUI();
        loadSettings();
        refreshClipList();
        setupEventListeners();
    }
    
    // Build UI
    function buildUI() {
        win = new Window('palette', 'Video Stabilizer', undefined, { resizeable: true });
        win.orientation = 'column';
        win.alignChildren = 'fill';
        win.spacing = 10;
        win.margins = 15;
        
        // Header
        const headerGroup = win.add('group');
        headerGroup.orientation = 'row';
        headerGroup.alignChildren = 'center';
        
        const logo = headerGroup.add('statictext', undefined, '🎬');
        logo.graphics.font = ScriptUI.newFont('Arial', 'Bold', 24);
        
        const titleGroup = headerGroup.add('group');
        titleGroup.orientation = 'column';
        
        const title = titleGroup.add('statictext', undefined, 'Video Stabilizer');
        title.graphics.font = ScriptUI.newFont('Arial', 'Bold', 16);
        
        const subtitle = titleGroup.add('statictext', undefined, 'AI-powered stabilization');
        subtitle.graphics.font = ScriptUI.newFont('Arial', 'Regular', 10);
        subtitle.graphics.foregroundColor = subtitle.graphics.newPen(subtitle.graphics.PenType.SOLID_COLOR, [0.5, 0.5, 0.5, 1]);
        
        headerGroup.add('button', undefined, '⚙', { name: 'settingsBtn' })
            .onClick = showSettings;
        
        // Clip selection
        const clipGroup = win.add('group');
        clipGroup.orientation = 'column';
        clipGroup.alignChildren = 'fill';
        
        const clipLabel = clipGroup.add('statictext', undefined, 'Selected Clips:');
        
        clipList = clipGroup.add('listbox', undefined, [], {
            multiselect: true,
            numberOfColumns: 2,
            showHeaders: true,
            columnTitles: ['Clip Name', 'Duration'],
            columnWidths: [250, 80],
        });
        clipList.preferredSize.height = 150;
        
        const clipButtons = clipGroup.add('group');
        clipButtons.orientation = 'row';
        clipButtons.add('button', undefined, 'Refresh').onClick = refreshClipList;
        clipButtons.add('button', undefined, 'Clear').onClick = () => { clipList.removeAll(); selectedClips = []; };
        
        // Settings
        const settingsGroup = win.add('panel', undefined, 'Stabilization Settings');
        settingsGroup.orientation = 'column';
        settingsGroup.alignChildren = 'fill';
        settingsGroup.spacing = 8;
        settingsGroup.margins = 10;
        
        // Algorithm
        const algoGroup = settingsGroup.add('group');
        algoGroup.orientation = 'row';
        algoGroup.add('statictext', undefined, 'Algorithm:').preferredSize.width = 100;
        algorithmDropdown = algoGroup.add('dropdownlist', undefined, [
            { text: 'Hybrid (Recommended)', value: 'hybrid' },
            { text: 'Traditional (Fast)', value: 'traditional' },
            { text: 'RAFT Optical Flow (Quality)', value: 'raft' },
            { text: 'StableNet (Deep Learning)', value: 'stable_net' },
            { text: 'DIFRINT (Best Quality)', value: 'difrint' },
        ]);
        algorithmDropdown.selection = 0;
        algorithmDropdown.preferredSize.width = 200;
        
        // Strength
        const strengthGroup = settingsGroup.add('group');
        strengthGroup.orientation = 'row';
        strengthGroup.add('statictext', undefined, 'Strength:').preferredSize.width = 100;
        strengthSlider = strengthGroup.add('slider', undefined, 0.8, 0.0, 1.0);
        strengthSlider.preferredSize.width = 150;
        const strengthValue = strengthGroup.add('statictext', undefined, '0.80');
        strengthValue.preferredSize.width = 40;
        strengthSlider.onChanging = function() {
            strengthValue.text = strengthSlider.value.toFixed(2);
        };
        
        // Output format
        const formatGroup = settingsGroup.add('group');
        formatGroup.orientation = 'row';
        formatGroup.add('statictext', undefined, 'Output:').preferredSize.width = 100;
        outputFormatDropdown = formatGroup.add('dropdownlist', undefined, [
            'MP4 (H.264)',
            'MP4 (H.265)',
            'MOV (ProRes)',
            'WebM (VP9)',
        ]);
        outputFormatDropdown.selection = 0;
        outputFormatDropdown.preferredSize.width = 200;
        
        // Rolling shutter
        rollingShutterCheckbox = settingsGroup.add('checkbox', undefined, 'Rolling Shutter Correction');
        rollingShutterCheckbox.value = true;
        
        // Advanced options (collapsible)
        advancedGroup = settingsGroup.add('group');
        advancedGroup.orientation = 'column';
        advancedGroup.visible = false;
        
        const cropGroup = advancedGroup.add('group');
        cropGroup.orientation = 'row';
        cropGroup.add('statictext', undefined, 'Crop Factor:').preferredSize.width = 100;
        const cropSlider = cropGroup.add('slider', undefined, 0.1, 0.0, 0.5);
        cropSlider.preferredSize.width = 150;
        const cropValue = cropGroup.add('statictext', undefined, '0.10');
        cropValue.preferredSize.width = 40;
        cropSlider.onChanging = function() {
            cropValue.text = cropSlider.value.toFixed(2);
        };
        
        const resolutionGroup = advancedGroup.add('group');
        resolutionGroup.orientation = 'row';
        resolutionGroup.add('statictext', undefined, 'Resolution:').preferredSize.width = 100;
        const resolutionDropdown = resolutionGroup.add('dropdownlist', undefined, [
            'Original',
            '4K (3840x2160)',
            '1080p (1920x1080)',
            '720p (1280x720)',
        ]);
        resolutionDropdown.selection = 0;
        resolutionDropdown.preferredSize.width = 200;
        
        // Progress
        const progressGroup = win.add('group');
        progressGroup.orientation = 'column';
        progressGroup.alignChildren = 'fill';
        progressGroup.spacing = 5;
        
        statusText = progressGroup.add('statictext', undefined, 'Ready');
        statusText.graphics.font = ScriptUI.newFont('Arial', 'Regular', 11);
        
        progressBar = progressGroup.add('progressbar', undefined, 0, 100);
        progressBar.preferredSize.height = 20;
        progressBar.visible = false;
        
        // Action buttons
        const buttonGroup = win.add('group');
        buttonGroup.orientation = 'row';
        buttonGroup.alignChildren = 'center';
        buttonGroup.spacing = 10;
        
        processButton = buttonGroup.add('button', undefined, 'Stabilize Selected', { name: 'processBtn' });
        processButton.preferredSize.width = 150;
        processButton.onClick = startProcessing;
        
        cancelButton = buttonGroup.add('button', undefined, 'Cancel', { name: 'cancelBtn' });
        cancelButton.preferredSize.width = 80;
        cancelButton.enabled = false;
        cancelButton.onClick = cancelProcessing;
        
        // Advanced toggle
        const advancedToggle = win.add('button', undefined, 'Show Advanced ▼');
        advancedToggle.onClick = function() {
            advancedGroup.visible = !advancedGroup.visible;
            advancedToggle.text = advancedGroup.visible ? 'Hide Advanced ▲' : 'Show Advanced ▼';
            win.layout.resize();
        };
        
        // Status bar
        const statusBar = win.add('group');
        statusBar.orientation = 'row';
        statusBar.add('statictext', undefined, 'v0.1.0 | ');
        const apiStatus = statusBar.add('statictext', undefined, '🔴 Disconnected');
        apiStatus.name = 'apiStatus';
        
        // Check API connection
        checkApiConnection().then(connected => {
            apiStatus.text = connected ? '🟢 Connected' : '🔴 Disconnected';
            apiStatus.graphics.foregroundColor = apiStatus.graphics.newPen(
                apiStatus.graphics.PenType.SOLID_COLOR,
                connected ? [0, 0.7, 0, 1] : [0.7, 0, 0, 1]
            );
        });
        
        win.layout.layout(true);
        win.layout.resize();
    }
    
    // Load saved settings
    function loadSettings() {
        try {
            const settings = app.preferences.getPrefAsString('VideoStabilizer', 'settings', '{}');
            const parsed = JSON.parse(settings);
            CONFIG.apiEndpoint = parsed.apiEndpoint || CONFIG.apiEndpoint;
            CONFIG.apiKey = parsed.apiKey || CONFIG.apiKey;
            CONFIG.defaultAlgorithm = parsed.defaultAlgorithm || CONFIG.defaultAlgorithm;
            CONFIG.defaultStrength = parsed.defaultStrength || CONFIG.defaultStrength;
            
            // Apply to UI
            const algoIndex = ['hybrid', 'traditional', 'raft', 'stable_net', 'difrint'].indexOf(CONFIG.defaultAlgorithm);
            if (algoIndex >= 0) algorithmDropdown.selection = algoIndex;
            strengthSlider.value = CONFIG.defaultStrength;
        } catch (e) {
            console.log('Failed to load settings:', e);
        }
    }
    
    // Save settings
    function saveSettings() {
        const settings = {
            apiEndpoint: CONFIG.apiEndpoint,
            apiKey: CONFIG.apiKey,
            defaultAlgorithm: algorithmDropdown.selection ? algorithmDropdown.selection.value : 'hybrid',
            defaultStrength: strengthSlider.value,
        };
        app.preferences.setPrefAsString('VideoStabilizer', 'settings', JSON.stringify(settings));
    }
    
    // Show settings dialog
    function showSettings() {
        const dialog = new Window('dialog', 'Settings', undefined, { resizeable: false });
        dialog.orientation = 'column';
        dialog.spacing = 10;
        dialog.margins = 20;
        
        const apiGroup = dialog.add('group');
        apiGroup.orientation = 'column';
        apiGroup.alignChildren = 'fill';
        
        apiGroup.add('statictext', undefined, 'API Endpoint:');
        const endpointField = apiGroup.add('edittext', undefined, CONFIG.apiEndpoint);
        endpointField.preferredSize.width = 400;
        
        apiGroup.add('statictext', undefined, 'API Key:');
        const keyField = apiGroup.add('edittext', undefined, CONFIG.apiKey);
        keyField.preferredSize.width = 400;
        keyField.properties = { noecho: true };
        
        const buttonGroup = dialog.add('group');
        buttonGroup.orientation = 'row';
        buttonGroup.alignment = 'right';
        
        buttonGroup.add('button', undefined, 'Cancel').onClick = () => dialog.close(0);
        buttonGroup.add('button', undefined, 'Save').onClick = () => {
            CONFIG.apiEndpoint = endpointField.text;
            CONFIG.apiKey = keyField.text;
            saveSettings();
            dialog.close(1);
        };
        
        dialog.show();
    }
    
    // Check API connection
    async function checkApiConnection() {
        try {
            const response = await fetch(`${CONFIG.apiEndpoint}/api/v1/health`, {
                method: 'GET',
                headers: { 'Authorization': `Bearer ${CONFIG.apiKey}` },
            });
            return response.ok;
        } catch {
            return false;
        }
    }
    
    // Refresh clip list from current sequence
    function refreshClipList() {
        clipList.removeAll();
        selectedClips = [];
        
        const sequence = app.project.activeSequence;
        if (!sequence) {
            statusText.text = 'No active sequence';
            return;
        }
        
        // Get video tracks
        for (let i = 0; i < sequence.videoTracks.numTracks; i++) {
            const track = sequence.videoTracks[i];
            for (let j = 0; j < track.clips.numItems; j++) {
                const clip = track.clips[j];
                if (clip.matchName === 'Clip') {
                    const projectItem = clip.projectItem;
                    if (projectItem && projectItem.type === ProjectItemType.FILE) {
                        selectedClips.push(clip);
                        const duration = formatTime(clip.end.seconds - clip.start.seconds);
                        clipList.add('item', projectItem.name);
                        clipList.items[clipList.items.length - 1].subItems[0].text = duration;
                    }
                }
            }
        }
        
        statusText.text = `Found ${selectedClips.length} clips in sequence`;
    }
    
    // Format time as MM:SS
    function formatTime(seconds) {
        const mins = Math.floor(seconds / 60);
        const secs = Math.floor(seconds % 60);
        return `${mins}:${secs.toString().padStart(2, '0')}`;
    }
    
    // Setup event listeners
    function setupEventListeners() {
        // Listen for selection changes
        app.project.activeSequenceChanged = refreshClipList;
    }
    
    // Start processing
    async function startProcessing() {
        if (selectedClips.length === 0) {
            alert('Please select clips to stabilize');
            return;
        }
        
        if (isProcessing) return;
        
        isProcessing = true;
        processButton.enabled = false;
        cancelButton.enabled = true;
        progressBar.visible = true;
        progressBar.value = 0;
        
        const algorithm = algorithmDropdown.selection.value;
        const strength = strengthSlider.value;
        const outputFormat = outputFormatDropdown.selection.index;
        const rollingShutter = rollingShutterCheckbox.value;
        
        statusText.text = 'Uploading clips...';
        
        try {
            // Process each clip
            for (let i = 0; i < selectedClips.length; i++) {
                if (!isProcessing) break;
                
                const clip = selectedClips[i];
                const projectItem = clip.projectItem;
                
                statusText.text = `Processing ${i + 1}/${selectedClips.length}: ${projectItem.name}`;
                progressBar.value = (i / selectedClips.length) * 100;
                
                // Get media path
                const mediaPath = projectItem.file.fsName;
                
                // Submit to API
                const jobId = await submitJob(mediaPath, {
                    algorithm,
                    strength,
                    output_format: ['mp4', 'mp4', 'mov', 'webm'][outputFormat],
                    rolling_shutter_correction: rollingShutter,
                });
                
                currentJobId = jobId;
                
                // Poll for completion
                const result = await waitForCompletion(jobId, (progress) => {
                    progressBar.value = (i / selectedClips.length) * 100 + (progress / selectedClips.length) * 100;
                    statusText.text = `${projectItem.name}: ${progress.toFixed(0)}%`;
                });
                
                if (result.status === 'completed') {
                    // Import stabilized clip
                    await importStabilizedClip(result.output_url, projectItem.name + '_stabilized');
                } else {
                    throw new Error(result.error_message || 'Processing failed');
                }
            }
            
            statusText.text = 'All clips processed successfully!';
            progressBar.value = 100;
            
        } catch (error) {
            statusText.text = 'Error: ' + error.message;
            console.error('Processing error:', error);
        } finally {
            isProcessing = false;
            processButton.enabled = true;
            cancelButton.enabled = false;
            progressBar.visible = false;
            currentJobId = null;
        }
    }
    
    // Submit job to API
    async function submitJob(filePath, options) {
        const formData = new FormData();
        formData.append('file', new File([filePath], filePath.split('\\').pop()));
        formData.append('algorithm', options.algorithm);
        formData.append('strength', options.strength);
        formData.append('output_format', options.output_format);
        formData.append('rolling_shutter_correction', options.rolling_shutter_correction);
        
        const response = await fetch(`${CONFIG.apiEndpoint}/api/v1/jobs`, {
            method: 'POST',
            headers: {
                'Authorization': `Bearer ${CONFIG.apiKey}`,
            },
            body: formData,
        });
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Failed to submit job');
        }
        
        const data = await response.json();
        return data.job_id;
    }
    
    // Wait for job completion
    async function waitForCompletion(jobId, onProgress) {
        return new Promise((resolve, reject) => {
            const poll = async () => {
                if (!isProcessing) {
                    reject(new Error('Cancelled'));
                    return;
                }
                
                try {
                    const response = await fetch(`${CONFIG.apiEndpoint}/api/v1/jobs/${jobId}`, {
                        headers: { 'Authorization': `Bearer ${CONFIG.apiKey}` },
                    });
                    
                    if (!response.ok) throw new Error('Failed to get job status');
                    
                    const job = await response.json();
                    
                    if (onProgress) onProgress(job.progress_percent || 0);
                    
                    if (job.status === 'completed') {
                        resolve(job);
                    } else if (job.status === 'failed') {
                        reject(new Error(job.error_message || 'Job failed'));
                    } else {
                        setTimeout(poll, 2000);
                    }
                } catch (error) {
                    reject(error);
                }
            };
            
            poll();
        });
    }
    
    // Import stabilized clip back to project
    async function importStabilizedClip(url, name) {
        // Download and import
        const response = await fetch(url);
        const blob = await response.blob();
        
        // Save to temp file and import
        // This would use Premiere's importFiles API
        console.log('Importing:', name, 'from', url);
    }
    
    // Cancel processing
    function cancelProcessing() {
        isProcessing = false;
        if (currentJobId) {
            // Cancel API job
            fetch(`${CONFIG.apiEndpoint}/api/v1/jobs/${currentJobId}`, {
                method: 'DELETE',
                headers: { 'Authorization': `Bearer ${CONFIG.apiKey}` },
            }).catch(() => {});
        }
        statusText.text = 'Cancelled';
    }
    
    // Initialize when panel loads
    initialize();
    
    // Expose for debugging
    $.global.VideoStabilizer = {
        win,
        CONFIG,
        refreshClipList,
    };
})();